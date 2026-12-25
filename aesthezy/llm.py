"""OpenAI-compatible LLM client (stdlib urllib): JSON chat, cache, daily guard, retries."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any

from . import config, db
from .util import sha256_text


class LLMError(RuntimeError):
    pass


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

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.cfg['base_url']}/chat/completions"
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.cfg.get("api_key"):
            headers["Authorization"] = f"Bearer {self.cfg['api_key']}"
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=float(self.cfg.get("timeout_s", 90))) as resp:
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
        )
        if not isinstance(res, dict):
            raise LLMError("LLM ping returned non-object JSON")
        return res

    def chat_json_raw(self, user_content: str, use_cache: bool = True) -> dict[str, Any]:
        """Send one raw user message (for specialized decision models) and parse JSON."""
        if not self.cfg.get("configured"):
            raise LLMError(
                "LLM provider is not configured. Set llm.base_url + llm.model (+ llm.api_key) "
                "in ~/.aesthezy/config.json or env AESTHEZY_LLM_BASE_URL / AESTHEZY_LLM_MODEL / AESTHEZY_LLM_API_KEY."
            )
        if not self.cfg.get("enabled"):
            raise LLMError("LLM provider is disabled (offline mode or llm.enabled=false).")
        if self._calls_today() >= int(self.cfg.get("max_calls_per_day", 500)):
            raise LLMError(
                f"daily LLM call limit reached (llm.max_calls_per_day={self.cfg.get('max_calls_per_day')})"
            )
        cache_key = sha256_text(f"{self.model}|raw|{user_content}")
        if use_cache:
            row = self.conn.execute("SELECT output FROM llm_cache WHERE key = ?", (cache_key,)).fetchone()
            if row is not None:
                try:
                    return json.loads(row[0])
                except ValueError:
                    pass
        started = time.time()
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": user_content}],
            "temperature": float(self.cfg.get("temperature", 0.0)),
        }
        try:
            data = self._post(body)
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
            if not content.strip():
                raise LLMError(f"LLM returned empty content (finish_reason={choice.get('finish_reason')})")
            parsed = _extract_json(content)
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
                "llm_call",
                actor="llm",
                target_type="model",
                target_id=self.model,
                detail={"ok": True, "ms": int((time.time() - started) * 1000), "raw": True},
            )
            return parsed
        except Exception as exc:  # noqa: BLE001
            db.audit(
                self.conn,
                "llm_call",
                actor="llm",
                target_type="model",
                target_id=self.model,
                detail={"ok": False, "ms": int((time.time() - started) * 1000), "raw": True, "error": str(exc)[:300]},
            )
            if isinstance(exc, LLMError):
                raise
            raise LLMError(f"LLM call failed: {exc}") from exc

    def chat_json(self, system: str, user: str, use_cache: bool = True) -> dict[str, Any]:
        if not self.cfg.get("configured"):
            raise LLMError(
                "LLM provider is not configured. Set llm.base_url + llm.model (+ llm.api_key) "
                "in ~/.aesthezy/config.json or env AESTHEZY_LLM_BASE_URL / AESTHEZY_LLM_MODEL / AESTHEZY_LLM_API_KEY."
            )
        if not self.cfg.get("enabled"):
            raise LLMError("LLM provider is disabled (offline mode or llm.enabled=false).")
        if self._calls_today() >= int(self.cfg.get("max_calls_per_day", 500)):
            raise LLMError(
                f"daily LLM call limit reached (llm.max_calls_per_day={self.cfg.get('max_calls_per_day')})"
            )

        prompt_hash = sha256_text(system)
        input_hash = sha256_text(user)
        cache_key = sha256_text(f"{self.model}|{prompt_hash}|{input_hash}")
        if use_cache:
            row = self.conn.execute("SELECT output FROM llm_cache WHERE key = ?", (cache_key,)).fetchone()
            if row is not None:
                try:
                    return json.loads(row[0])
                except ValueError:
                    pass

        base_body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": float(self.cfg.get("temperature", 0.0)),
            "max_tokens": int(self.cfg.get("max_output_tokens", 1200)),
        }
        started = time.time()
        last_err: Exception | None = None
        use_response_format = True
        for attempt in range(2):
            body = dict(base_body)
            if use_response_format:
                body["response_format"] = {"type": "json_object"}
            if attempt == 1:
                body["messages"] = [
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": user + "\n\nReturn ONLY a single valid JSON object, no prose, no markdown.",
                    },
                ]
            try:
                data = self._post(body)
                choice = data["choices"][0]
                content = choice["message"].get("content") or ""
                if not content.strip():
                    finish = choice.get("finish_reason")
                    if finish == "length" and attempt == 0:
                        base_body["max_tokens"] = min(8192, int(base_body["max_tokens"]) * 2)
                        continue
                    raise LLMError(
                        f"LLM returned empty content (finish_reason={finish}); "
                        "if this is a reasoning model, increase llm.max_output_tokens"
                    )
                parsed = _extract_json(content)
                self.conn.execute(
                    "INSERT OR REPLACE INTO llm_cache(key, model, prompt_hash, input_hash, output, created_at) VALUES (?,?,?,?,?,?)",
                    (cache_key, self.model, prompt_hash, input_hash, json.dumps(parsed, ensure_ascii=False), db.now_ts()),
                )
                db.audit(
                    self.conn,
                    "llm_call",
                    actor="llm",
                    target_type="model",
                    target_id=self.model,
                    detail={"ok": True, "ms": int((time.time() - started) * 1000), "attempt": attempt + 1},
                )
                return parsed
            except LLMError as exc:
                last_err = exc
                msg = str(exc)
                if "response_format" in msg and attempt == 0:
                    use_response_format = False
                    continue
                if ("HTTP 429" in msg or "HTTP 5" in msg or "request failed" in msg) and attempt == 0:
                    time.sleep(2.0)
                    continue
                break
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                last_err = exc
                if attempt == 0:
                    continue
                break
        db.audit(
            self.conn,
            "llm_call",
            actor="llm",
            target_type="model",
            target_id=self.model,
            detail={"ok": False, "ms": int((time.time() - started) * 1000), "error": str(last_err)[:300]},
        )
        raise LLMError(f"LLM call failed: {last_err}")
