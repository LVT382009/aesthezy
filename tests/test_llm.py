from __future__ import annotations

import json

import pytest

from aesthezy import config, db, doctor
from aesthezy.llm import LLMClient, LLMError
from aesthezy.retain import RetainError, retain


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
    assert "Return ONLY a single valid JSON object" in mock_server.requests[1]["body"]["messages"][1]["content"]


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
    assert conn.execute("SELECT count(*) FROM audit_log WHERE action='llm_call' AND detail LIKE '%\"ok\": false%'").fetchone()[0] == 1


def test_ping_not_configured_and_disabled(conn):
    c1 = LLMClient(conn, cfg=_cfg("", configured=False))
    with pytest.raises(LLMError, match="not configured"):
        c1.ping()
    c2 = LLMClient(conn, cfg=_cfg("http://127.0.0.1:1/v1", enabled=False))
    with pytest.raises(LLMError, match="disabled"):
        c2.ping()


def _capy_cfg(base_url, **over):
    cfg = _cfg(base_url, **over)
    cfg.update(
        {
            "provider": "capy",
            "model": "particle/particle-1",
            "api_key": "capy_test_key",
            "capy_project_id": "proj_test",
            "capy_reasoning_mode": "none",
            "capy_timeout_s": 5,
            "capy_poll_initial_s": 0.01,
            "capy_poll_max_s": 0.02,
            "capy_ping_thread": False,
        }
    )
    cfg.update(over)
    return cfg


def test_capy_ping_models_present_and_missing(conn, capy_server):
    client = LLMClient(conn, cfg=_capy_cfg(capy_server.base_url))
    out = client.ping()
    assert out["ok"] is True
    assert out["provider"] == "capy"
    assert out["model"] == "particle/particle-1"
    assert out["free"] is True
    assert [(r["method"], r["path"]) for r in capy_server.requests] == [("GET", "/api/v1/models")]
    assert not any(r["method"] == "POST" for r in capy_server.requests)

    capy_server.models = [{"id": "other/model", "billing": "Free"}]
    with pytest.raises(LLMError, match="not found in /models"):
        client.ping()


def test_capy_ping_requires_project_id_and_key(conn, capy_server):
    client = LLMClient(conn, cfg=_capy_cfg(capy_server.base_url, capy_project_id=""))
    with pytest.raises(LLMError, match="projectId is required"):
        client.ping()
    client = LLMClient(conn, cfg=_capy_cfg(capy_server.base_url, api_key=""))
    with pytest.raises(LLMError, match="API key is required"):
        client.ping()


def test_capy_chat_json_create_poll_messages_and_cache(conn, capy_server):
    client = LLMClient(conn, cfg=_capy_cfg(capy_server.base_url))
    out = client.chat_json("sys prompt", "user text")
    assert out["summary"] == "User prefers dark mode."
    assert out["category"] == "preferences"
    paths = [(r["method"], r["path"]) for r in capy_server.requests]
    assert paths[0] == ("POST", "/api/v1/threads")
    assert ("GET", "/api/v1/threads/thr_1") in paths
    assert ("GET", "/api/v1/threads/thr_1/messages") in paths
    create = capy_server.requests[0]["body"]
    assert create["projectId"] == "proj_test"
    assert create["model"] == {"modelId": "particle/particle-1", "reasoningMode": "none"}
    assert create["requestId"] and len(create["requestId"]) <= 191
    assert "sys prompt" in create["message"] and "user text" in create["message"]
    assert "JSON" in create["message"]
    assert capy_server.requests[0]["headers"].get("Authorization") == "Bearer capy_test_key"
    assert conn.execute("SELECT count(*) FROM llm_cache").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM audit_log WHERE action='llm_call' AND detail LIKE '%\"ok\": true%'").fetchone()[0] == 1
    n = len(capy_server.requests)
    assert client.chat_json("sys prompt", "user text") == out
    assert len(capy_server.requests) == n


def test_capy_messages_pagination(conn, capy_server):
    capy_server.messages_by_cursor = {
        None: {"items": [{"source": "user", "text": "q"}], "cursor": "c1"},
        "c1": {
            "items": [
                {"source": "assistant", "text": "{\"summary\": \"paged\", \"category\": \"other\", \"facts\": []}"}
            ],
            "cursor": None,
        },
    }
    client = LLMClient(conn, cfg=_capy_cfg(capy_server.base_url))
    out = client.chat_json("s", "u")
    assert out["summary"] == "paged"
    assert any(r["path"] == "/api/v1/threads/thr_1/messages?after=c1" for r in capy_server.requests)


def test_capy_failed_status(conn, capy_server):
    capy_server.thread_statuses = ["working", "failed"]
    client = LLMClient(conn, cfg=_capy_cfg(capy_server.base_url))
    with pytest.raises(LLMError, match="failed"):
        client.chat_json("s", "u")
    assert conn.execute("SELECT count(*) FROM audit_log WHERE action='llm_call' AND detail LIKE '%\"ok\": false%'").fetchone()[0] == 1


def test_capy_timeout(conn, capy_server, monkeypatch):
    capy_server.thread_statuses = ["working"]
    monkeypatch.setattr("aesthezy.llm.time.sleep", lambda _s: None)
    client = LLMClient(conn, cfg=_capy_cfg(capy_server.base_url, capy_timeout_s=0.05))
    with pytest.raises(LLMError, match="timed out"):
        client.chat_json("s", "u")


def test_capy_http_errors(conn, capy_server):
    capy_server.models_status = 401
    client = LLMClient(conn, cfg=_capy_cfg(capy_server.base_url))
    with pytest.raises(LLMError, match="Capy HTTP 401"):
        client.ping()
    capy_server.models_status = 200
    capy_server.create_statuses = [404]
    with pytest.raises(LLMError, match="Capy HTTP 404"):
        client.chat_json("s", "u")


def test_capy_create_retry_same_request_id(conn, capy_server, monkeypatch):
    capy_server.create_statuses = [500, 200]
    monkeypatch.setattr("aesthezy.llm.time.sleep", lambda _s: None)
    client = LLMClient(conn, cfg=_capy_cfg(capy_server.base_url))
    out = client.chat_json("s", "u")
    assert out["summary"] == "User prefers dark mode."
    posts = [r for r in capy_server.requests if r["method"] == "POST"]
    assert len(posts) == 2
    assert posts[0]["body"]["requestId"] == posts[1]["body"]["requestId"]


def test_capy_no_json(conn, capy_server):
    capy_server.messages_by_cursor = {
        None: {"items": [{"source": "assistant", "text": "not json at all"}], "cursor": None}
    }
    client = LLMClient(conn, cfg=_capy_cfg(capy_server.base_url))
    with pytest.raises(LLMError, match="did not contain a JSON object"):
        client.chat_json("s", "u")


def test_capy_retain_writes_nothing_on_failure(conn, capy_server, fake_embedder):
    capy_server.thread_statuses = ["working", "failed"]
    client = LLMClient(conn, cfg=_capy_cfg(capy_server.base_url))
    with pytest.raises(RetainError):
        retain(conn, "I prefer dark mode.", embedder=fake_embedder, llm=client, preflight=False)
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM summaries").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM sources").fetchone()[0] == 0


def test_config_provider_default_and_capy_autodetect(conn, monkeypatch):
    monkeypatch.setattr("aesthezy.config.load_file_config", lambda: {})
    monkeypatch.delenv("AESTHEZY_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("AESTHEZY_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("AESTHEZY_LLM_MODEL", raising=False)
    monkeypatch.delenv("AESTHEZY_LLM_API_KEY", raising=False)
    monkeypatch.delenv("AESTHEZY_CAPY_PROJECT_ID", raising=False)
    monkeypatch.delenv("CAPY_PROJECT_ID", raising=False)
    cfg = config.resolve_llm_config(conn)
    assert cfg["provider"] == "openai"
    monkeypatch.setenv("AESTHEZY_LLM_BASE_URL", "https://api.capy.ai/api/v1")
    monkeypatch.setenv("AESTHEZY_LLM_MODEL", "particle/particle-1")
    monkeypatch.setenv("AESTHEZY_LLM_API_KEY", "capy_test_key")
    monkeypatch.setenv("CAPY_PROJECT_ID", "proj_env")
    cfg = config.resolve_llm_config(conn)
    assert cfg["provider"] == "capy"
    assert cfg["capy_project_id"] == "proj_env"
    assert cfg["capy_reasoning_mode"] == "none"


def test_cli_init_capy_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("AESTHEZY_HOME", str(tmp_path / "home"))
    from aesthezy import cli

    rc = cli.main(
        [
            "--db",
            str(tmp_path / "cli.db"),
            "init",
            "--no-input",
            "--llm-provider",
            "capy",
            "--llm-base-url",
            "https://api.capy.ai/api/v1",
            "--llm-model",
            "particle/particle-1",
            "--capy-project-id",
            "proj_cli",
        ]
    )
    assert rc == 0
    saved = json.loads((tmp_path / "home" / "config.json").read_text(encoding="utf-8"))
    assert saved["llm"]["provider"] == "capy"
    assert saved["llm"]["capy_project_id"] == "proj_cli"


def test_doctor_reports_capy_provider_and_model(tmp_path, monkeypatch, capy_server):
    monkeypatch.setenv("AESTHEZY_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AESTHEZY_LLM_PROVIDER", "capy")
    monkeypatch.setenv("AESTHEZY_LLM_BASE_URL", capy_server.base_url)
    monkeypatch.setenv("AESTHEZY_LLM_MODEL", "particle/particle-1")
    monkeypatch.setenv("AESTHEZY_LLM_API_KEY", "capy_test_key")
    monkeypatch.setenv("CAPY_PROJECT_ID", "proj_test")
    monkeypatch.setattr(
        "aesthezy.doctor.models.list_models",
        lambda: [
            {"name": "blink", "present": True},
            {"name": "mmarco", "present": True},
        ],
    )
    db_path = tmp_path / "doctor.db"
    c = db.init_db(db_path)
    c.close()
    out = doctor.run_doctor(db_path, ping=True)
    assert out["llm"]["provider"] == "capy"
    assert out["llm"]["capy_project_id_set"] is True
    assert out["llm"]["capy_model"]["present"] is True
    assert out["llm"]["capy_model"]["free"] is True
    assert out["llm"]["ping"]["ok"] is True


def test_code_fence_json(conn, mock_server):
    mock_server.responses.append(
        (200, {"choices": [{"message": {"content": "```json\n{\"summary\": \"ok\", \"category\": \"other\", \"facts\": []}\n```"}}]})
    )
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url))
    out = client.chat_json("sys", "hello")
    assert out["summary"] == "ok"
