from __future__ import annotations

import json

import pytest

from aesthezy import config
from aesthezy.llm import LLMClient, LLMError


def _cfg(base_url, **over):
    cfg = {
        "base_url": base_url,
        "model": "mock-model",
        "api_key": "test-key",
        "configured": True,
        "enabled": True,
        "offline": False,
        "temperature": 0.0,
        "max_output_tokens": 500,
        "max_input_tokens": 4000,
        "timeout_s": 10,
        "max_calls_per_day": 50,
        "batch_messages": 20,
    }
    cfg.update(over)
    return cfg


def test_chat_json_success_and_cache(conn, mock_server):
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url))
    out = client.chat_json("sys", "user text")
    assert out["category"] == "preferences"
    assert len(mock_server.requests) == 1
    req = mock_server.requests[0]
    assert req["path"] == "/v1/chat/completions"
    assert req["headers"].get("Authorization") == "Bearer test-key"
    assert req["body"]["response_format"] == {"type": "json_object"}
    # cached
    out2 = client.chat_json("sys", "user text")
    assert out2 == out
    assert len(mock_server.requests) == 1
    assert conn.execute("SELECT count(*) FROM llm_cache").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM audit_log WHERE action='llm_call' AND detail LIKE '%\"ok\": true%'").fetchone()[0] == 1


def test_response_format_fallback(conn, mock_server):
    mock_server.responses.append((400, {"error": {"message": "response_format is not supported"}}))
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url))
    out = client.chat_json("sys", "hello")
    assert out["summary"]
    assert len(mock_server.requests) == 2
    assert "response_format" not in mock_server.requests[1]["body"]


def test_retry_on_500(conn, mock_server):
    mock_server.responses.append((500, {"error": {"message": "server error"}}))
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url))
    out = client.chat_json("sys", "hello")
    assert out["summary"]
    assert len(mock_server.requests) == 2


def test_invalid_json_retry(conn, mock_server):
    mock_server.responses.append((200, {"choices": [{"message": {"content": "not json at all"}}]}))
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url))
    out = client.chat_json("sys", "hello")
    assert out["summary"]
    assert len(mock_server.requests) == 2
    assert "Your previous output was not valid JSON" in mock_server.requests[1]["body"]["messages"][1]["content"]


def test_invalid_json_twice_raises(conn, mock_server):
    bad = (200, {"choices": [{"message": {"content": "still not json"}}]})
    mock_server.responses.extend([bad, bad])
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url))
    with pytest.raises(LLMError):
        client.chat_json("sys", "hello")
    assert conn.execute("SELECT count(*) FROM audit_log WHERE action='llm_call' AND detail LIKE '%\"ok\": false%'").fetchone()[0] == 1


def test_daily_guard(conn, mock_server):
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url, max_calls_per_day=1))
    client.chat_json("sys", "one")
    with pytest.raises(LLMError, match="daily LLM call limit"):
        client.chat_json("sys", "two")
    assert len(mock_server.requests) == 1


def test_not_configured_and_disabled(conn):
    c1 = LLMClient(conn, cfg=_cfg("", configured=False))
    with pytest.raises(LLMError, match="not configured"):
        c1.chat_json("s", "u")
    c2 = LLMClient(conn, cfg=_cfg("http://127.0.0.1:1/v1", enabled=False))
    with pytest.raises(LLMError, match="disabled"):
        c2.chat_json("s", "u")


def test_ping_success_and_failure(conn, mock_server):
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url))
    out = client.ping()
    assert isinstance(out, dict)
    assert len(mock_server.requests) == 1
    # ping bypasses the cache: a second ping sends another request
    client.ping()
    assert len(mock_server.requests) == 2
    bad = (200, {"choices": [{"message": {"content": "not json"}}]})
    mock_server.responses.extend([bad, bad])
    with pytest.raises(LLMError):
        client.ping()
    assert conn.execute("SELECT count(*) FROM audit_log WHERE action='llm_ping' AND detail LIKE '%\"ok\": false%'").fetchone()[0] == 1


def test_ping_not_configured_and_disabled(conn):
    c1 = LLMClient(conn, cfg=_cfg("", configured=False))
    with pytest.raises(LLMError, match="not configured"):
        c1.ping()
    c2 = LLMClient(conn, cfg=_cfg("http://127.0.0.1:1/v1", enabled=False))
    with pytest.raises(LLMError, match="disabled"):
        c2.ping()


def test_chat_json_streaming_sse(conn, mock_server):
    mock_server.sse = True
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url))
    out = client.chat_json("sys", "stream me")
    assert out["category"] == "preferences"
    req = mock_server.requests[0]
    assert req["body"]["stream"] is True
    assert req["headers"].get("Accept") == "text/event-stream"


def test_chat_json_streaming_can_be_disabled(conn, mock_server):
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url, stream=False))
    out = client.chat_json("sys", "no stream")
    assert out["category"] == "preferences"
    req = mock_server.requests[0]
    assert "stream" not in req["body"]
    assert req["headers"].get("Accept") == "application/json"


def test_resolve_llm_config_reads_stream_and_thinking_from_file(conn, tmp_path, monkeypatch):
    monkeypatch.setenv("AESTHEZY_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(exist_ok=True)
    (tmp_path / "home" / "config.json").write_text(
        json.dumps(
            {
                "llm": {
                    "base_url": "http://example.test/v1",
                    "model": "mock-model",
                    "stream": False,
                    "thinking": "disabled",
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = config.resolve_llm_config(conn, offline=False)
    assert cfg["stream"] is False
    assert cfg["thinking"] == "disabled"
    assert cfg["max_output_tokens"] == 16384
    monkeypatch.setenv("AESTHEZY_LLM_MAX_OUTPUT_TOKENS", "20000")
    assert config.resolve_llm_config(conn, offline=False)["max_output_tokens"] == 20000


def test_length_retry_doubles_and_stops(conn, mock_server):
    bad = (200, {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]})
    mock_server.responses.extend([bad, bad, bad])
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url, max_output_tokens=100))
    with pytest.raises(LLMError, match="truncated"):
        client.chat_json("sys", "long")
    assert [r["body"]["max_tokens"] for r in mock_server.requests] == [100, 200, 400]


def test_code_fence_json(conn, mock_server):
    mock_server.responses.append(
        (200, {"choices": [{"message": {"content": "```json\n{\"summary\": \"ok\", \"category\": \"other\", \"facts\": []}\n```"}}]})
    )
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url))
    out = client.chat_json("sys", "hello")
    assert out["summary"] == "ok"
