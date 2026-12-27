"""OpenAI-compatible LLM client (stdlib urllib): JSON chat, cache, daily guard, retries."""
from __future__ import annotations

import json
import random
import re
import time
import urllib.error
import urllib.request
from typing import Any

from . import config, db
from .util import sha256_text


class LLMError(RuntimeError):
    pass


class LLMTruncatedError(LLMError):
    pass


class _SchemaError(ValueError):
    pass


def _run_validator(validator: Any, value: Any) -> bool:
    if validator is None:
        return True
    try:
        result = validator(value)
    except Exception as exc:
        raise _SchemaError(str(exc)) from exc
    if result is False:
        raise _SchemaError("schema validation failed")
    return True


def _strip_code_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def _extract_json(text: str) -> dict[str, Any]:
    t = _strip_code_fence(text)
    try:
        data = json.loads(t)
        if isinstance(data, dict):
            return data
    except ValueError:
        pass
    start = t.find("{")
    end = t.rfind("}")
    if start != -1 and end > start:
        data = json.loads(t[start : end + 1])
        if isinstance(data, dict):
            return data
    raise ValueError("not a JSON object")


_QUOTA_RE = re.compile(r"(?i)(prevent abuse|free resources|not been recharged|free quota|recharge|insufficient balance|top up)")


def _is_quota_message(text: str) -> bool:
    t = str(text or "").strip()
    if not t or len(t) > 800 or t.startswith("{"):
        return False
    return bool(_QUOTA_RE.search(t))


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return ""


def _parse_sse_lines(lines: list[str]) -> dict[str, Any]:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    usage: Any = None
    model: str | None = None
    response_id: str | None = None
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            chunk = json.loads(payload)
        except ValueError as exc:
            raise LLMError(f"LLM stream returned invalid JSON chunk: {payload[:200]}") from exc
        if not isinstance(chunk, dict):
            continue
        if chunk.get("id"):
            response_id = str(chunk["id"])
        if chunk.get("model"):
            model = str(chunk["model"])
        if chunk.get("usage"):
            usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if not choices:
            continue
        choice = choices[0] or {}
        delta = choice.get("delta") or choice.get("message") or {}
        content = _content_text(delta.get("content"))
        if content:
            content_parts.append(content)
        reasoning = _content_text(delta.get("reasoning_content") or delta.get("reasoning"))
        if reasoning:
            reasoning_parts.append(reasoning)
        if choice.get("finish_reason"):
            finish_reason = str(choice["finish_reason"])
    message: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_parts:
        message["reasoning_content"] = "".join(reasoning_parts)
    result: dict[str, Any] = {
        "id": response_id,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }
    if usage is not None:
        result["usage"] = usage
    return result


class LLMClient:
    def __init__(self, conn, cfg: dict[str, Any] | None = None, offline: bool | None = None) -> None:
        self.conn = conn
        self.cfg = cfg or config.resolve_llm_config(conn, offline=offline)

    @property
    def configured(self) -> bool:
        return bool(self.cfg.get("configured"))

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("enabled"))

    @property
    def model(self) -> str:
        return str(self.cfg.get("model") or "")

    def _calls_today(self) -> int:
        day_start = int(time.time()) - (int(time.time()) % 86400)
        row = self.conn.execute(
            "SELECT count(*) FROM audit_log WHERE action='llm_call' AND ts >= ?", (day_start,)
        ).fetchone()
        return int(row[0])

    def _post(self, body: dict[str, Any], *, stream: bool | None = None) -> dict[str, Any]:
        use_stream = bool(self.cfg.get("stream", True)) if stream is None else stream
        payload = dict(body)
        if use_stream:
            payload["stream"] = True
        thinking = str(self.cfg.get("thinking") or "auto").strip().lower()
        base_url = str(self.cfg.get("base_url") or "")
        if thinking in {"enabled", "disabled"} and ("z.ai" in base_url.lower() or "glm" in self.model.lower()):
            payload["thinking"] = {"type": thinking}
        url = f"{self.cfg['base_url']}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if use_stream else "application/json",
            "User-Agent": "Aesthezy/0.1",
        }
        if self.cfg.get("api_key"):
            headers["Authorization"] = f"Bearer {self.cfg['api_key']}"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=float(self.cfg.get("timeout_s", 90))) as resp:
                content_type = str(resp.headers.get("Content-Type") or "").lower()
                if "text/event-stream" in content_type:
                    lines = [raw.decode("utf-8", errors="replace") for raw in resp]
                    return _parse_sse_lines(lines)
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise LLMError(f"LLM HTTP {exc.code}: {detail}") from exc
        except Exception as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        if raw.lstrip().startswith("data:"):
            return _parse_sse_lines(raw.splitlines())
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise LLMError("LLM returned non-JSON response") from exc

    def ping(self) -> dict[str, Any]:
        """Send a minimal request to verify the configured model actually responds."""
        if not self.cfg.get("configured"):
            raise LLMError(
                "LLM provider is not configured. Set llm.base_url + llm.model (+ llm.api_key) "
                "in ~/.aesthezy/config.json or env AESTHEZY_LLM_BASE_URL / AESTHEZY_LLM_MODEL / AESTHEZY_LLM_API_KEY."
            )
        if not self.cfg.get("enabled"):
            raise LLMError("LLM provider is disabled (offline mode or llm.enabled=false).")
        res = self.chat_json(
            'You are a health check. Reply with ONLY one JSON object: {"ok": true}',
            "ping",
            use_cache=False,
            count_limit=False,
            audit_action="llm_ping",
        )
        if not isinstance(res, dict):
            raise LLMError("LLM ping returned non-object JSON")
        return res

    def chat_json_raw(
        self,
        user_content: str,
        use_cache: bool = True,
        validator: Any = None,
        count_limit: bool = True,
        audit_action: str = "llm_call",
    ) -> dict[str, Any]:
        """Send one raw user message (for specialized decision models) and parse JSON."""
        if not self.cfg.get("configured"):
            raise LLMError(
                "LLM provider is not configured. Set llm.base_url + llm.model (+ llm.api_key) "
                "in ~/.aesthezy/config.json or env AESTHEZY_LLM_BASE_URL / AESTHEZY_LLM_MODEL / AESTHEZY_LLM_API_KEY."
            )
        if not self.cfg.get("enabled"):
            raise LLMError("LLM provider is disabled (offline mode or llm.enabled=false).")
        cache_key = sha256_text(
            f"{self.cfg.get('base_url', '')}|{self.model}|{self.cfg.get('temperature', 0.0)}|"
            f"{self.cfg.get('max_output_tokens', 16384)}|{self.cfg.get('thinking', 'auto')}|raw|{user_content}"
        )
        if use_cache:
            row = self.conn.execute("SELECT output FROM llm_cache WHERE key = ?", (cache_key,)).fetchone()
            if row is not None:
                try:
                    cached = json.loads(row[0])
                    if _run_validator(validator, cached):
                        return cached
                except Exception:
                    pass
        if count_limit and self._calls_today() >= int(self.cfg.get("max_calls_per_day", 500)):
            raise LLMError(
                f"daily LLM call limit reached (llm.max_calls_per_day={self.cfg.get('max_calls_per_day')})"
            )
        started = time.time()
        base_body = {
            "model": self.model,
            "messages": [{"role": "user", "content": user_content}],
            "temperature": float(self.cfg.get("temperature", 0.0)),
            "max_tokens": int(self.cfg.get("max_output_tokens", 16384)),
        }
        last_err: Exception | None = None
        attempts = 0
        length_retries = 0
        quota_attempts = 0
        while True:
            attempts += 1
            body = dict(base_body)
            try:
                data = self._post(body, stream=False)
                choice = data["choices"][0]
                finish = choice.get("finish_reason")
                content = choice["message"].get("content") or ""
                if finish in {"length", "max_tokens"}:
                    current_max = int(base_body["max_tokens"])
                    next_max = min(65536, current_max * 2)
                    if length_retries < 2 and next_max > current_max:
                        base_body["max_tokens"] = next_max
                        length_retries += 1
                        continue
                    raise LLMTruncatedError(
                        f"LLM output truncated (finish_reason={finish}, max_tokens={current_max})"
                    )
                if not content.strip():
                    if attempts < 4:
                        time.sleep(min(30.0, 2.0 * attempts) * random.uniform(0.7, 1.3))
                        continue
                    raise LLMError(f"LLM returned empty content (finish_reason={finish})")
                if _is_quota_message(content):
                    if quota_attempts < 3:
                        quota_attempts += 1
                        time.sleep(10.0 * quota_attempts)
                        continue
                    raise LLMError(f"LLM provider quota/abuse message: {content[:200]}")
                parsed = _extract_json(content)
                _run_validator(validator, parsed)
                self.conn.execute(
                    "INSERT OR REPLACE INTO llm_cache(key, model, prompt_hash, input_hash, output, created_at) VALUES (?,?,?,?,?,?)",
                    (
                        cache_key,
                        self.model,
                        sha256_text("raw"),
                        sha256_text(user_content),
                        json.dumps(parsed, ensure_ascii=False),
                        db.now_ts(),
                    ),
                )
                db.audit(
                    self.conn,
                    audit_action,
                    actor="llm",
                    target_type="model",
                    target_id=self.model,
                    detail={"ok": True, "ms": int((time.time() - started) * 1000), "raw": True, "attempt": attempts},
                )
                return parsed
            except LLMTruncatedError as exc:
                last_err = exc
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                msg = str(exc)
                retryable = (
                    "HTTP 429" in msg
                    or "HTTP 5" in msg
                    or "request failed" in msg
                    or "empty content" in msg
                    or isinstance(exc, ValueError)
                )
                if retryable and attempts < 4:
                    time.sleep(min(30.0, 2.0 * attempts) * random.uniform(0.7, 1.3))
                    continue
                break
        db.audit(
            self.conn,
            audit_action,
            actor="llm",
            target_type="model",
            target_id=self.model,
            detail={"ok": False, "ms": int((time.time() - started) * 1000), "raw": True, "error": str(last_err)[:300]},
        )
        if isinstance(last_err, LLMError):
            raise last_err
        raise LLMError(f"LLM call failed: {last_err}") from last_err

    def chat_json(
        self,
        system: str,
        user: str,
        use_cache: bool = True,
        validator: Any = None,
        count_limit: bool = True,
        audit_action: str = "llm_call",
    ) -> dict[str, Any]:
        if not self.cfg.get("configured"):
            raise LLMError(
                "LLM provider is not configured. Set llm.base_url + llm.model (+ llm.api_key) "
                "in ~/.aesthezy/config.json or env AESTHEZY_LLM_BASE_URL / AESTHEZY_LLM_MODEL / AESTHEZY_LLM_API_KEY."
            )
        if not self.cfg.get("enabled"):
            raise LLMError("LLM provider is disabled (offline mode or llm.enabled=false).")

        prompt_hash = sha256_text(system)
        input_hash = sha256_text(user)
        cache_key = sha256_text(
            f"{self.cfg.get('base_url', '')}|{self.model}|{self.cfg.get('temperature', 0.0)}|"
            f"{self.cfg.get('max_output_tokens', 16384)}|{self.cfg.get('thinking', 'auto')}|{prompt_hash}|{input_hash}"
        )
        if use_cache:
            row = self.conn.execute("SELECT output FROM llm_cache WHERE key = ?", (cache_key,)).fetchone()
            if row is not None:
                try:
                    cached = json.loads(row[0])
                    if _run_validator(validator, cached):
                        return cached
                except Exception:
                    pass
        if count_limit and self._calls_today() >= int(self.cfg.get("max_calls_per_day", 500)):
            raise LLMError(
                f"daily LLM call limit reached (llm.max_calls_per_day={self.cfg.get('max_calls_per_day')})"
            )

        base_body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": float(self.cfg.get("temperature", 0.0)),
            "max_tokens": int(self.cfg.get("max_output_tokens", 16384)),
        }
        started = time.time()
        last_err: Exception | None = None
        use_response_format = True
        json_attempt = 0
        schema_attempt = 0
        retry_note = ""
        http_attempt = 0
        length_retries = 0
        empty_retries = 0
        quota_attempts = 0
        stream_override: bool | None = None
        attempts = 0
        while True:
            attempts += 1
            body = dict(base_body)
            if use_response_format:
                body["response_format"] = {"type": "json_object"}
            if retry_note:
                body["messages"] = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user + retry_note},
                ]
            try:
                data = self._post(body, stream=stream_override)
                choice = data["choices"][0]
                finish = choice.get("finish_reason")
                content = choice["message"].get("content") or ""
                if finish in {"length", "max_tokens"}:
                    current_max = int(base_body["max_tokens"])
                    next_max = min(65536, current_max * 2)
                    if length_retries < 2 and next_max > current_max:
                        base_body["max_tokens"] = next_max
                        length_retries += 1
                        continue
                    raise LLMTruncatedError(
                        f"LLM output truncated (finish_reason={finish}, max_tokens={current_max})"
                    )
                if not content.strip():
                    if empty_retries < 2:
                        empty_retries += 1
                        stream_override = False if empty_retries == 1 else None
                        continue
                    raise LLMError(f"LLM returned empty content (finish_reason={finish})")
                if _is_quota_message(content):
                    if quota_attempts < 3:
                        quota_attempts += 1
                        time.sleep(10.0 * quota_attempts)
                        continue
                    raise LLMError(f"LLM provider quota/abuse message: {content[:200]}")
                parsed = _extract_json(content)
                _run_validator(validator, parsed)
                self.conn.execute(
                    "INSERT OR REPLACE INTO llm_cache(key, model, prompt_hash, input_hash, output, created_at) VALUES (?,?,?,?,?,?)",
                    (cache_key, self.model, prompt_hash, input_hash, json.dumps(parsed, ensure_ascii=False), db.now_ts()),
                )
                db.audit(
                    self.conn,
                    audit_action,
                    actor="llm",
                    target_type="model",
                    target_id=self.model,
                    detail={"ok": True, "ms": int((time.time() - started) * 1000), "attempt": attempts},
                )
                return parsed
            except LLMTruncatedError as exc:
                last_err = exc
                break
            except LLMError as exc:
                last_err = exc
                msg = str(exc)
                if "response_format" in msg and json_attempt == 0:
                    use_response_format = False
                    continue
                if ("HTTP 429" in msg or "HTTP 5" in msg or "request failed" in msg) and http_attempt < 6:
                    base_delay = 2.0 if http_attempt == 0 else min(90.0, 5.0 * (2 ** (http_attempt - 1)))
                    time.sleep(base_delay * random.uniform(0.7, 1.3))
                    http_attempt += 1
                    continue
                break
            except _SchemaError as exc:
                last_err = exc
                if schema_attempt == 0:
                    schema_attempt = 1
                    retry_note = (
                        f"\n\nYour previous output did not match the required schema: {exc}. "
                        "Return ONLY one valid JSON object matching the schema."
                    )
                    continue
                break
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                last_err = exc
                if json_attempt == 0:
                    json_attempt = 1
                    use_response_format = False
                    retry_note = (
                        f"\n\nYour previous output was not valid JSON: {exc}. "
                        "Return ONLY one valid JSON object."
                    )
                    continue
                break
        db.audit(
            self.conn,
            audit_action,
            actor="llm",
            target_type="model",
            target_id=self.model,
            detail={"ok": False, "ms": int((time.time() - started) * 1000), "error": str(last_err)[:300]},
        )
        if isinstance(last_err, LLMError):
            raise last_err
        raise LLMError(f"LLM call failed: {last_err}") from last_err
