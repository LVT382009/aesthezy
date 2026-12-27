from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aesthezy import Memory, cli, config, db, doctor, models


def _env(monkeypatch, mock_server, tmp_path):
    monkeypatch.setenv("AESTHEZY_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AESTHEZY_LLM_BASE_URL", mock_server.base_url)
    monkeypatch.setenv("AESTHEZY_LLM_MODEL", "mock-model")
    monkeypatch.setenv("AESTHEZY_LLM_API_KEY", "k")
    monkeypatch.setenv("AESTHEZY_DECISION_ENABLED", "0")
    monkeypatch.setattr("aesthezy.config.load_file_config", lambda: {})


def test_memory_roundtrip(tmp_path, monkeypatch, mock_server, fake_embedder, fake_reranker):
    _env(monkeypatch, mock_server, tmp_path)
    m = Memory(tmp_path / "mem.db")
    res = m.retain("I prefer dark mode and Python 3.12.", embedder=fake_embedder)
    assert res["summary_id"] and res["fact_ids"]
    packet = m.recall("dark mode", embedder=fake_embedder, reranker=fake_reranker)
    assert packet["abstain"] is False
    assert packet["items"]
    assert "dark mode" in packet["text"].lower()
    fid = res["fact_ids"][0]
    out = m.forget(fact_id=fid, verify=True)
    assert out["clean"] is True
    assert m.recall("dark mode", embedder=fake_embedder, reranker=None)["abstain"] in (True, False)
    m.close()


def test_memory_retain_without_llm_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("AESTHEZY_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AESTHEZY_LLM_BASE_URL", "")
    monkeypatch.setenv("AESTHEZY_LLM_MODEL", "")
    monkeypatch.setenv("AESTHEZY_LLM_API_KEY", "")
    monkeypatch.setattr("aesthezy.config.load_file_config", lambda: {})
    m = Memory(tmp_path / "mem.db")
    with pytest.raises(Exception, match="LLM provider is required"):
        m.retain("I prefer dark mode.")
    m.close()


def _run_cli(args, env, cwd):
    return subprocess.run(
        [sys.executable, "-m", "aesthezy", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


@pytest.mark.skipif(not models.model_present("blink"), reason="blink model not downloaded")
def test_cli_end_to_end(tmp_path, mock_server):
    home = tmp_path / "home"
    env = dict(os.environ)
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    env.update(
        {
            "AESTHEZY_HOME": str(home),
            "AESTHEZY_LLM_BASE_URL": mock_server.base_url,
            "AESTHEZY_LLM_MODEL": "mock-model",
            "AESTHEZY_LLM_API_KEY": "k",
            "AESTHEZY_DECISION_ENABLED": "0",
            "AESTHEZY_DISABLE_RERANKER": "1",
            "AESTHEZY_BLINK_DIR": str(Path.home() / ".aesthezy" / "models" / "blink"),
            "PYTHONIOENCODING": "utf-8",
        }
    )
    dbp = str(tmp_path / "cli.db")
    r = _run_cli(["--db", dbp, "init", "--no-input"], env, tmp_path)
    assert r.returncode == 0, r.stderr
    init_out = json.loads(r.stdout)
    assert init_out["llm_configured"] is False  # env vars are not written to config.json

    r = _run_cli(["--db", dbp, "retain", "I prefer dark mode and Python 3.12."], env, tmp_path)
    assert r.returncode == 0, r.stderr
    ret = json.loads(r.stdout)
    assert ret["summary_id"] and ret["fact_ids"]

    r = _run_cli(["--db", dbp, "recall", "dark mode"], env, tmp_path)
    assert r.returncode == 0, r.stderr
    rec = json.loads(r.stdout)
    assert rec["abstain"] is False
    assert rec["items"]
    assert "instruction_authority" in rec

    r = _run_cli(["--db", dbp, "doctor"], env, tmp_path)
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    assert doc["ok"] is True
    assert doc["llm"]["configured"] is True
    assert doc["raw_tables_present"] == []

    fid = ret["fact_ids"][0]
    r = _run_cli(["--db", dbp, "forget", "--id", f"fact:{fid}"], env, tmp_path)
    assert r.returncode == 0, r.stderr
    fg = json.loads(r.stdout)
    assert fg["clean"] is True

    r = _run_cli(["--db", dbp, "verify", "--forget", f"fact:{fid}"], env, tmp_path)
    assert r.returncode == 0, r.stderr
    ver = json.loads(r.stdout)
    assert ver["clean"] is True

    r = _run_cli(["--db", dbp, "audit", "--limit", "5"], env, tmp_path)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["count"] > 0


def test_cli_config_and_reindex(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AESTHEZY_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("aesthezy.config.load_file_config", lambda: {})
    dbp = tmp_path / "cli.db"
    assert cli.main(["--db", str(dbp), "init", "--no-input"]) == 0
    capsys.readouterr()
    assert cli.main(["--db", str(dbp), "config", "set", "llm.max_output_tokens", "20000"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"key": "llm.max_output_tokens", "value": 20000}
    assert cli.main(["--db", str(dbp), "config", "get", "llm.max_output_tokens"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"key": "llm.max_output_tokens", "value": 20000}
    assert cli.main(["--db", str(dbp), "config", "list"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["llm.max_output_tokens"] == 20000
    assert cli.main(["--db", str(dbp), "reindex"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "facts" in out and "summaries" in out
    assert cli.main(["--db", str(dbp), "cleanup"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "audit_deleted" in out and "cache_deleted" in out


def test_doctor_warns_reserved_deep_tier(tmp_path, monkeypatch):
    monkeypatch.setenv("AESTHEZY_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("aesthezy.config.load_file_config", lambda: {})
    dbp = tmp_path / "doc.db"
    conn = db.init_db(dbp)
    config.set_setting(conn, "deep_tier.enabled", True)
    conn.commit()
    conn.close()
    res = doctor.run_doctor(dbp, ping=False, offline=True)
    assert any("deep_tier.enabled is reserved" in w for w in res["warnings"])
