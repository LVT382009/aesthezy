"""Shared pytest fixtures: fake embedder/reranker/LLM, mock OpenAI-compatible server, DB."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import pytest

from aesthezy import db


class FakeEmbedder:
    model_id = "fake-embedder"
    dim = 256

    def encode(self, texts: list[str] | str) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in re.findall(r"[\w]+", (text or "").lower(), flags=re.UNICODE):
                h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out


class FakeReranker:
    def score(self, query: str, docs: list[str]) -> list[float]:
        q = set(re.findall(r"[\w]+", query.lower()))
        out = []
        for d in docs:
            words = set(re.findall(r"[\w]+", d.lower()))
            overlap = len(q & words) / max(1, len(q))
            out.append(float(min(1.0, 0.2 + overlap)))
        return out


class FakeLLM:
    """Deterministic LLM double: extracts identifiers into facts (tests the Google rule)."""

    def __init__(self, model: str = "mock-model", fail: bool = False) -> None:
        self.model = model
        self.enabled = True
        self.configured = True
        self.fail = fail
        self.calls: list[tuple[str, str]] = []
        self.override: dict[str, Any] | None = None
        self.pings = 0
        self.ping_fail = False

    def ping(self) -> dict[str, Any]:
        self.pings += 1
        if self.ping_fail:
            from aesthezy.llm import LLMError

            raise LLMError("mock LLM ping failure")
        return {"ok": True}

    def chat_json(self, system: str, user: str) -> dict[str, Any]:
        self.calls.append((system, user))
        if self.fail:
            from aesthezy.llm import LLMError

            raise LLMError("mock LLM failure")
        if self.override is not None:
            return self.override
        lines = [ln for ln in user.splitlines() if re.match(r"^\[\d+\]", ln)]
        texts = []
        for ln in lines:
            m = re.match(r"^\[\d+\]\s+\w+\s+\([^)]*\):\s*(.*)$", ln)
            texts.append(m.group(1) if m else ln)
        joined = " ".join(texts)
        low = joined.lower()
        if any(k in low for k in ("python", "bug", "error", "code", "api", "function", "repo")):
            category = "coding"
        elif any(k in low for k in ("prefer", "like", "love", "favorite", "thích")):
            category = "preferences"
        elif any(k in low for k in ("project", "plan", "roadmap")):
            category = "project_context"
        else:
            category = "other"
        facts: list[dict[str, Any]] = []
        # Every technical identifier becomes its own fact (verbatim).
        id_patterns = [
            r"\b[A-Z]{2,}_\d+\b",
            r"\b[\w-]+\.(?:py|js|ts|json|md|txt|onnx|db)\b",
            r"\b\d+\.\d+(?:\.\d+)?\b",
            r"\b\d{4}-\d{2}-\d{2}\b",
            r"https?://[^\s]+",
        ]
        seen = set()
        for pat in id_patterns:
            for m in re.findall(pat, joined):
                if m not in seen:
                    seen.add(m)
                    facts.append({"text": m, "network": "world", "confidence": 0.9})
        for sent in re.split(r"(?<=[.!?])\s+", joined):
            sent = sent.strip()
            if len(sent.split()) >= 3 and sent not in seen:
                seen.add(sent)
                net = "opinion" if any(k in sent.lower() for k in ("prefer", "like", "love", "thích")) else "world"
                facts.append({"text": sent, "subject": None, "predicate": None, "object": None, "network": net, "confidence": 0.7})
        entities = []
        for name in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", joined):
            if name.lower() not in {"the", "this", "that"} and name not in [e["name"] for e in entities]:
                entities.append({"name": name, "type": "other"})
        summary = joined[:600] if joined else "empty"
        return {"summary": summary, "category": category, "facts": facts, "entities": entities}


class MockOpenAIServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.responses: list[tuple[int, dict[str, Any]]] = []
        self.default_content = json.dumps(
            {
                "summary": "User prefers dark mode and Python 3.12.",
                "category": "preferences",
                "facts": [
                    {"text": "User prefers dark mode.", "subject": "user", "predicate": "prefers", "object": "dark mode", "network": "opinion", "confidence": 0.9},
                    {"text": "User uses Python 3.12.", "subject": "user", "predicate": "uses", "object": "Python 3.12", "network": "world", "confidence": 0.9},
                ],
                "entities": [{"name": "Python", "type": "tool"}],
            }
        )
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                try:
                    body = json.loads(raw)
                except ValueError:
                    body = {}
                server.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                if server.responses:
                    status, payload = server.responses.pop(0)
                else:
                    status, payload = 200, {
                        "id": "mock",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": server.default_content}, "finish_reason": "stop"}],
                        "usage": {"total_tokens": 10},
                    }
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def fake_reranker() -> FakeReranker:
    return FakeReranker()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def conn(tmp_path):
    c = db.init_db(tmp_path / "test.db")
    yield c
    c.close()


class MockCapyServer:
    """Mock Capy Threads API: /models, /threads, /threads/{id}, /threads/{id}/messages."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.models: list[dict[str, Any]] = [
            {
                "id": "particle/particle-1",
                "name": "Particle 1",
                "billing": "Free",
                "reasoningModes": ["none", "low", "medium", "high"],
            }
        ]
        self.models_status = 200
        self.create_statuses: list[int] = [200]
        self.thread_status_code = 200
        self.messages_status = 200
        self.thread_statuses: list[str] = ["working", "idle"]
        self.messages_by_cursor: dict[str | None, dict[str, Any]] = {
            None: {
                "items": [
                    {"source": "user", "text": "hello"},
                    {
                        "source": "assistant",
                        "text": json.dumps(
                            {
                                "summary": "User prefers dark mode.",
                                "category": "preferences",
                                "facts": [
                                    {
                                        "text": "User prefers dark mode.",
                                        "subject": "user",
                                        "predicate": "prefers",
                                        "object": "dark mode",
                                        "network": "opinion",
                                        "confidence": 0.9,
                                    }
                                ],
                                "entities": [],
                            }
                        ),
                    },
                ],
                "cursor": None,
            }
        }
        self.threads: dict[str, dict[str, Any]] = {}
        self._thread_seq = 0
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _record(self, method: str, body: Any = None) -> None:
                server.requests.append(
                    {
                        "method": method,
                        "path": self.path,
                        "headers": dict(self.headers),
                        "body": body,
                    }
                )

            def do_GET(self) -> None:
                self._record("GET")
                path = self.path.split("?", 1)[0]
                if path == "/api/v1/models":
                    if server.models_status != 200:
                        self._send(server.models_status, {"error": "models error"})
                        return
                    self._send(200, {"items": server.models, "default": {"modelId": "particle/particle-1", "source": "capy"}})
                    return
                if path.startswith("/api/v1/threads/") and path.endswith("/messages"):
                    if server.messages_status != 200:
                        self._send(server.messages_status, {"error": "messages error"})
                        return
                    tid = path[len("/api/v1/threads/") : -len("/messages")]
                    query = self.path.split("?", 1)[1] if "?" in self.path else ""
                    after = None
                    for part in query.split("&"):
                        if part.startswith("after="):
                            from urllib.parse import unquote

                            after = unquote(part[len("after=") :])
                    page = server.messages_by_cursor.get(after)
                    if page is None:
                        self._send(404, {"error": "cursor not found"})
                        return
                    self._send(200, page)
                    return
                if path.startswith("/api/v1/threads/"):
                    if server.thread_status_code != 200:
                        self._send(server.thread_status_code, {"error": "thread error"})
                        return
                    tid = path[len("/api/v1/threads/") :]
                    thread = server.threads.get(tid)
                    if thread is None:
                        self._send(404, {"error": "thread not found"})
                        return
                    seq = thread["statuses"]
                    status = seq.pop(0) if len(seq) > 1 else (seq[0] if seq else "idle")
                    self._send(200, {"id": tid, "status": status, "error": "mock failure" if status == "failed" else None})
                    return
                self._send(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                try:
                    body = json.loads(raw)
                except ValueError:
                    body = {}
                self._record("POST", body)
                if self.path.split("?", 1)[0] == "/api/v1/threads":
                    status = server.create_statuses.pop(0) if len(server.create_statuses) > 1 else (server.create_statuses[0] if server.create_statuses else 200)
                    if status != 200:
                        self._send(status, {"error": "create error"})
                        return
                    server._thread_seq += 1
                    tid = f"thr_{server._thread_seq}"
                    server.threads[tid] = {
                        "body": body,
                        "statuses": list(server.thread_statuses),
                    }
                    self._send(200, {"id": tid, "status": "working"})
                    return
                self._send(404, {"error": "not found"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/api/v1"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def mock_server():
    srv = MockOpenAIServer()
    yield srv
    srv.close()


@pytest.fixture
def capy_server():
    srv = MockCapyServer()
    yield srv
    srv.close()
