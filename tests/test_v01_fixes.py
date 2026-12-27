from __future__ import annotations

import importlib.util
import io
import json
import urllib.error
from pathlib import Path

import pytest

from aesthezy import config, db, decide, embed, index
from aesthezy.llm import LLMClient, LLMError, LLMTruncatedError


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


def test_ping_not_counted_by_daily_guard(conn, mock_server):
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url, max_calls_per_day=1))
    client.ping()
    client.ping()
    assert conn.execute("SELECT count(*) FROM audit_log WHERE action='llm_ping'").fetchone()[0] == 2
    out = client.chat_json("sys", "hello")
    assert out["summary"]


def test_cache_hit_at_daily_limit(conn, mock_server):
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url, max_calls_per_day=1))
    first = client.chat_json("sys", "same")
    second = client.chat_json("sys", "same")
    assert first == second
    assert len(mock_server.requests) == 1


def test_schema_validator_retries_once_and_not_cached(conn, mock_server):
    bad = (200, {"choices": [{"message": {"content": json.dumps({"bad": 1})}}]})
    mock_server.responses.append(bad)
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url))
    out = client.chat_json("sys", "u", validator=lambda r: "summary" in r)
    assert out["summary"]
    assert len(mock_server.requests) == 2
    assert conn.execute("SELECT count(*) FROM llm_cache").fetchone()[0] == 1
    # invalid twice -> not cached
    conn.execute("DELETE FROM llm_cache")
    mock_server.responses.extend([bad, bad])
    with pytest.raises(LLMError):
        client.chat_json("sys", "u2", validator=lambda r: "summary" in r)
    assert conn.execute("SELECT count(*) FROM llm_cache").fetchone()[0] == 0


def test_chat_json_raw_max_tokens_and_truncation(conn, mock_server):
    bad = (200, {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]})
    mock_server.responses.extend([bad, bad, bad])
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url, max_output_tokens=100))
    with pytest.raises(LLMTruncatedError):
        client.chat_json_raw("raw prompt")
    assert [r["body"]["max_tokens"] for r in mock_server.requests] == [100, 200, 400]


def test_embed_classify_http_error():
    assert embed.classify_http_error(402, "other requests in progress") == "contention"
    assert embed.classify_http_error(402, "insufficient balance") == "billing"
    assert embed.classify_http_error(402, "try again later") == "non_retryable"
    assert embed.classify_http_error(429, "rate limited") == "retryable"
    assert embed.classify_http_error(500, "boom") == "retryable"
    assert embed.classify_http_error(400, "bad") == "non_retryable"


def _http_error(code, detail):
    return urllib.error.HTTPError(
        "https://example.test/v1/embeddings", code, "err", {}, io.BytesIO(detail.encode("utf-8"))
    )


def test_402_contention_retries_then_raises(monkeypatch):
    calls = []
    sleeps = []

    def fake_urlopen(req, timeout=60):
        calls.append(req)
        raise _http_error(402, "other requests in progress")

    monkeypatch.setattr("aesthezy.embed.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("aesthezy.embed.time.sleep", lambda s: sleeps.append(s))
    emb = embed.RemoteEmbedder(api_key="k")
    with pytest.raises(embed.EmbeddingContentionError):
        emb.encode(["hello"])
    assert len(calls) == 4
    assert len(sleeps) == 3


def test_402_billing_fails_fast(monkeypatch):
    calls = []

    def fake_urlopen(req, timeout=60):
        calls.append(req)
        raise _http_error(402, "insufficient balance")

    monkeypatch.setattr("aesthezy.embed.urllib.request.urlopen", fake_urlopen)
    emb = embed.RemoteEmbedder(api_key="k")
    with pytest.raises(embed.EmbeddingBillingError):
        emb.encode(["hello"])
    assert len(calls) == 1


def test_decide_json_explicit_false_and_thresholds(conn, mock_server):
    def resp(relevant, confidence):
        return (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"decisions": [{"id": "fact:1", "relevant": relevant, "confidence": confidence, "reason": "x"}]}
                            )
                        }
                    }
                ]
            },
        )

    mock_server.responses.append(resp(False, 0.99))
    cfg = _cfg(mock_server.base_url)
    client = LLMClient(conn, cfg=cfg)
    out = decide.decide_candidates(
        conn,
        "Any tips for better battery life?",
        [{"type": "fact", "id": 1, "text": "x", "category": "personal", "trust": "trusted"}],
        client=client,
        cfg=cfg,
    )
    assert out["decisions"]["fact:1"]["relevant"] is False

    mock_server.responses.append(resp(True, 0.01))
    out = decide.decide_candidates(
        conn,
        "Any tips for better battery life?",
        [{"type": "fact", "id": 1, "text": "x", "category": "personal", "trust": "trusted"}],
        client=client,
        cfg=cfg,
    )
    assert out["decisions"]["fact:1"]["relevant"] is False

    mock_server.responses.append(resp(True, 0.5))
    out = decide.decide_candidates(
        conn,
        "How long did it take?",
        [{"type": "fact", "id": 1, "text": "x", "category": "personal", "trust": "trusted"}],
        client=client,
        cfg=cfg,
    )
    assert out["decisions"]["fact:1"]["relevant"] is False


def test_decide_typesafe_state_metadata(conn, mock_server):
    mock_server.responses.append(
        (200, {"choices": [{"message": {"content": json.dumps({"answers": {"c0": {"noul": 0.9}}})}}]})
    )
    cfg = _cfg(mock_server.base_url)
    cfg["format"] = "typesafe"
    client = LLMClient(conn, cfg=cfg)
    out = decide.decide_candidates(
        conn,
        "What is my favorite color?",
        [{"type": "fact", "id": 1, "text": "The user likes green.", "category": "preferences", "trust": "trusted", "ts": 123}],
        client=client,
        cfg=cfg,
    )
    assert out["decisions"]["fact:1"]["relevant"] is True
    sent = mock_server.requests[-1]["body"]["messages"][0]["content"]
    assert "category=preferences" in sent
    assert "trust=trusted" in sent
    assert "ts=123" in sent


def test_index_empty_rebuild_does_not_pin(conn):
    out = index.rebuild(conn, "some-model")
    assert out["model"] == "some-model"
    assert conn.execute("SELECT value FROM settings WHERE key='vector.index_model'").fetchone() is None


def test_index_active_model_prefers_vec(conn, fake_embedder):
    conn.execute(
        "INSERT INTO facts(bank_id, network, category, text, content_hash, created_at, updated_at) VALUES ('default','world','other','hello','h',1,1)"
    )
    fid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    v = fake_embedder.encode(["hello"])[0]
    index.store_embedding(conn, "fact", fid, "model-a", v, 1)
    index.store_embedding(conn, "fact", fid, "model-b", v, 2)
    index.rebuild(conn, "model-a")
    assert index.vec_index_model(conn) == ("model-a", "settings")
    assert index.active_model(conn) == "model-a"


def test_forget_session_strips_shared_source(conn, fake_embedder, fake_llm, tmp_path):
    fake_llm.override = {
        "summary": "User prefers dark mode.",
        "category": "preferences",
        "facts": [{"text": "The user prefers dark mode.", "subject": "user", "predicate": "prefers", "object": "dark mode", "network": "opinion", "confidence": 0.9}],
        "entities": [],
    }
    from aesthezy.retain import retain

    retain(conn, [{"text": "I prefer dark mode.", "session_id": "s1"}], embedder=fake_embedder, llm=fake_llm)
    retain(conn, [{"text": "I prefer dark mode.", "session_id": "s2"}], embedder=fake_embedder, llm=fake_llm)
    row = conn.execute("SELECT id, source_ids FROM facts").fetchone()
    assert len(json.loads(row["source_ids"])) == 2
    from aesthezy.forget import forget

    out = forget(conn, tmp_path / "test.db", session="s1", verify=True)
    assert out["stripped_facts"] == 1
    assert out["deleted_facts"] == 0
    row2 = conn.execute("SELECT source_ids FROM facts WHERE id=?", (row["id"],)).fetchone()
    assert len(json.loads(row2["source_ids"])) == 1


def _bench_module():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("bench_longmemeval", root / "scripts" / "bench_longmemeval.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_bench_precheck_and_parse_correct():
    bench = _bench_module()
    assert bench.is_clear_abstention("I don't know. Alex is the answer.") is False
    assert bench.is_clear_abstention("I don't know. Harvard.") is False
    assert bench.is_clear_abstention("I'm not sure.") is True
    assert bench.parse_correct("1.") is True
    assert bench.parse_correct([True]) is True
    assert bench.parse_correct([{"correct": True}]) is True
    assert bench.parse_correct(None) is False
    assert bench.parse_correct([True, False]) is False


def test_bench_dev_split_and_isolation_guard():
    bench = _bench_module()
    data = [
        {"question_id": f"q{i}", "question_type": "t" if i % 2 else "u"}
        for i in range(10)
    ]
    dev = bench.select_dev_split(data, dev_size=4, seed=42)
    assert len(dev) == 4
    assert len(bench.nondev_split(data, dev)) == 6
    assert bench.select_dev_split(data, dev_size=4, seed=42) == dev
    assert bench.session_in_cutoff("2023/05/30 (Tue) 08:29", db.parse_ts("2023/05/30 (Tue) 08:08")) is True
    assert bench.session_in_cutoff("2023/05/31 (Wed) 00:01", db.parse_ts("2023/05/30 (Tue) 08:08")) is False
    with pytest.raises(RuntimeError):
        bench.assert_isolated_db(Path.home() / "aesthezy.db")
