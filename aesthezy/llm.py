"""LLM client: OpenAI-compatible chat + Capy Threads API, JSON cache, daily guard, retries."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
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
    def provider(self) -> str:
        return str(self.cfg.get("provider") or "openai").strip().lower()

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

    def _require_ready(self) -> None:
        if not self.cfg.get("configured"):
            raise LLMError(
                "LLM provider is not configured. Set llm.base_url + llm.model (+ llm.api_key) "
                "in ~/.aesthezy/config.json or env AESTHEZY_LLM_BASE_URL / AESTHEZY_LLM_MODEL / AESTHEZY_LLM_API_KEY."
            )
        if not self.cfg.get("enabled"):
            raise LLMError("LLM provider is disabled (offline mode or llm.enabled=false).")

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

    # ---- Capy Threads API -------------------------------------------------

    def _capy_headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.cfg.get("api_key"):
            headers["Authorization"] = f"Bearer {self.cfg['api_key']}"
        return headers

    def _capy_require(self, *, require_project: bool = True) -> None:
        if not str(self.cfg.get("api_key") or "").strip():
            raise LLMError(
                "Capy API key is required for provider='capy'. Set llm.api_key in "
                "~/.aesthezy/config.json or env AESTHEZY_LLM_API_KEY (key starts with capy_)."
            )
        if require_project and not str(self.cfg.get("capy_project_id") or "").strip():
            raise LLMError(
                "Capy projectId is required for provider='capy'. Set llm.capy_project_id in "
                "~/.aesthezy/config.json or env CAPY_PROJECT_ID (create/select a project at capy.ai)."
            )

    def _capy_request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{str(self.cfg.get('base_url') or '').rstrip('/')}{path}"
        headers = self._capy_headers()
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=float(self.cfg.get("timeout_s", 90))) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise LLMError(f"Capy HTTP {exc.code}: {detail}") from exc
        except Exception as exc:
            raise LLMError(f"Capy request failed: {exc}") from exc
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise LLMError("Capy returned non-JSON response") from exc
        if not isinstance(parsed, dict):
            raise LLMError("Capy returned non-object JSON")
        return parsed

    def capy_model_info(self) -> dict[str, Any]:
        """Return the configured model entry from GET /models (no thread created)."""
        self._capy_require(require_project=False)
        data = self._capy_request("GET", "/models")
        items = data.get("items")
        if not isinstance(items, list):
            raise LLMError("Capy /models returned no items")
        for item in items:
            if isinstance(item, dict) and str(item.get("id") or "") == self.model:
                return item
        raise LLMError(f"Capy model {self.model!r} not found in /models ({len(items)} models available)")

    def _capy_create_thread(self, message: str) -> tuple[str, dict[str, Any]]:
        self._capy_require(require_project=True)
        request_id = uuid.uuid4().hex
        body = {
            "requestId": request_id,
            "projectId": str(self.cfg.get("capy_project_id") or "").strip(),
            "message": message,
            "model": {
                "modelId": self.model,
                "reasoningMode": str(self.cfg.get("capy_reasoning_mode") or "none"),
            },
        }
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                data = self._capy_request("POST", "/threads", body=body)
                thread_id = data.get("id")
                if not thread_id:
                    raise LLMError("Capy create thread returned no id")
                return str(thread_id), data
            except LLMError as exc:
                last_err = exc
                msg = str(exc)
                if attempt == 0 and ("HTTP 5" in msg or "HTTP 429" in msg or "request failed" in msg):
                    time.sleep(1.0)
                    continue
                raise
        raise LLMError(f"Capy create thread failed: {last_err}")

    def _capy_poll(self, thread_id: str) -> dict[str, Any]:
        timeout = float(self.cfg.get("capy_timeout_s", 180))
        deadline = time.monotonic() + timeout
        delay = float(self.cfg.get("capy_poll_initial_s", 1.0))
        max_delay = float(self.cfg.get("capy_poll_max_s", 10.0))
        last_status = ""
        while True:
            data = self._capy_request("GET", f"/threads/{urllib.parse.quote(thread_id, safe='')}")
            status = str(data.get("status") or "").strip().lower()
            last_status = status
            if status == "idle":
                return data
            if status == "failed":
                err = data.get("error") or data.get("message") or ""
                raise LLMError(f"Capy thread {thread_id} failed" + (f": {err}" if err else ""))
            if status == "archived":
                raise LLMError(f"Capy thread {thread_id} was archived before completing")
            if status not in {"working", "waiting"}:
                raise LLMError(f"Capy thread {thread_id} returned unexpected status: {status!r}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LLMError(
                    f"Capy thread {thread_id} timed out after {timeout:g}s (last status={last_status})"
                )
            time.sleep(min(delay, remaining))
            delay = min(max_delay, delay + 1.0)

    def _capy_messages(self, thread_id: str) -> str:
        cursor: str | None = None
        seen: set[str] = set()
        assistant_texts: list[str] = []
        for _ in range(1000):
            path = f"/threads/{urllib.parse.quote(thread_id, safe='')}/messages"
            if cursor is not None:
                path += "?after=" + urllib.parse.quote(str(cursor), safe="")
            data = self._capy_request("GET", path)
            items = data.get("items") or []
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and str(item.get("source") or "").lower() == "assistant":
                        text = str(item.get("text") or "").strip()
                        if text:
                            assistant_texts.append(text)
            next_cursor = data.get("cursor")
            if not next_cursor:
                break
            next_cursor_s = str(next_cursor)
            if next_cursor_s in seen:
                raise LLMError("Capy messages pagination cursor loop")
            seen.add(next_cursor_s)
            cursor = next_cursor_s
        else:
            raise LLMError("Capy messages pagination exceeded limit")
        if not assistant_texts:
            raise LLMError(f"Capy thread {thread_id} returned no assistant message")
        return assistant_texts[-1]

    def _capy_complete(self, system: str, user: str) -> dict[str, Any]:
        message = (
            "You are a JSON-only backend. Do not use tools, files, PRs, or ask questions. "
            "Reply with a single JSON object only, no prose, no markdown.\n\n"
            f"SYSTEM:\n{system}\n\nUSER:\n{user}\n\n"
            "Return ONLY a single valid JSON object."
        )
        thread_id, _ = self._capy_create_thread(message)
        self._capy_poll(thread_id)
        text = self._capy_messages(thread_id)
        try:
            return _extract_json(text)
        except ValueError as exc:
            raise LLMError(f"Capy assistant reply did not contain a JSON object: {text[:200]}") from exc

    # ---- public API -------------------------------------------------------

    def ping(self) -> dict[str, Any]:
        """Verify the configured provider/model. Capy ping uses GET /models (no thread/cost)."""
        self._require_ready()
        if self.provider == "capy":
            self._capy_require(require_project=True)
            info = self.capy_model_info()
            billing = str(info.get("billing") or "")
            out: dict[str, Any] = {
                "ok": True,
                "provider": "capy",
                "model": self.model,
                "billing": billing,
                "free": billing.strip().lower() == "free",
            }
            if bool(self.cfg.get("capy_ping_thread")):
                out["thread"] = self._capy_complete(
                    'You are a health check. Reply with ONLY one JSON object: {"ok": true}',
                    "ping",
                )
            return out
        res = self.chat_json(
            'You are a health check. Reply with ONLY one JSON object: {"ok": true}',
            "ping",
            use_cache=False,
        )
        if not isinstance(res, dict):
            raise LLMError("LLM ping returned non-object JSON")
        return res

    def chat_json(self, system: str, user: str, use_cache: bool = True) -> dict[str, Any]:
        self._require_ready()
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

        started = time.time()
        if self.provider == "capy":
            try:
                parsed = self._capy_complete(system, user)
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
                    detail={"ok": True, "ms": int((time.time() - started) * 1000), "provider": "capy"},
                )
                return parsed
            except Exception as exc:  # noqa: BLE001
                db.audit(
                    self.conn,
                    "llm_call",
                    actor="llm",
                    target_type="model",
                    target_id=self.model,
                    detail={"ok": False, "ms": int((time.time() - started) * 1000), "provider": "capy", "error": str(exc)[:300]},
                )
                raise LLMError(f"LLM call failed: {exc}") from exc

        base_body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": float(self.cfg.get("temperature", 0.0)),
            "max_tokens": int(self.cfg.get("max_output_tokens", 1200)),
        }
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
