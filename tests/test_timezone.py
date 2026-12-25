from __future__ import annotations

import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from aesthezy import cli, config, db
from aesthezy.retain import retain


def test_parse_ts_uses_configured_timezone():
    hcm = ZoneInfo("Asia/Ho_Chi_Minh")
    ts = db.parse_ts("2026-01-01", tz=hcm)
    assert ts == int(datetime(2025, 12, 31, 17, 0, tzinfo=timezone.utc).timestamp())
    assert db.parse_ts("2026-01-01") == int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
    assert db.parse_ts("2026-01-01T07:00:00+07:00", tz=hcm) == ts + 7 * 3600
    assert db.parse_ts("2023/05/20 (Sat) 02:21", tz=hcm) == int(
        datetime(2023, 5, 19, 19, 21, tzinfo=timezone.utc).timestamp()
    )


def test_timezone_config_validation_and_env(conn, monkeypatch):
    assert config.resolve_timezone_name(conn) == "UTC"
    config.set_setting(conn, "timezone", "Asia/Ho_Chi_Minh")
    conn.commit()
    assert config.resolve_timezone_name(conn) == "Asia/Ho_Chi_Minh"
    assert config.get_timezone(conn).key == "Asia/Ho_Chi_Minh"
    monkeypatch.setenv("AESTHEZY_TIMEZONE", "UTC")
    assert config.resolve_timezone_name(conn) == "UTC"
    with pytest.raises(ValueError, match="unknown timezone"):
        config.validate_timezone("Mars/Olympus")


def test_retain_uses_timezone_for_message_and_fact_timestamps(conn, fake_embedder, fake_llm):
    config.set_setting(conn, "timezone", "Asia/Ho_Chi_Minh")
    conn.commit()
    fake_llm.override = {
        "summary": "User lives in Hanoi.",
        "category": "personal",
        "facts": [
            {
                "text": "User lives in Hanoi.",
                "subject": "user",
                "predicate": "lives_in",
                "object": "Hanoi",
                "network": "world",
                "confidence": 0.9,
            }
        ],
        "entities": [],
    }
    res = retain(conn, [{"text": "I live in Hanoi.", "ts": "2026-01-01"}], embedder=fake_embedder, llm=fake_llm)
    expected = db.parse_ts("2026-01-01", tz=ZoneInfo("Asia/Ho_Chi_Minh"))
    assert conn.execute("SELECT ts FROM sources WHERE id=?", (res["sources"][0],)).fetchone()[0] == expected
    assert conn.execute("SELECT valid_from FROM facts WHERE id=?", (res["fact_ids"][0],)).fetchone()[0] == expected
    assert conn.execute("SELECT valid_from FROM summaries WHERE id=?", (res["summary_id"],)).fetchone()[0] == expected


def test_recall_as_of_summaries_use_timezone(conn, fake_embedder, fake_llm):
    from aesthezy.recall import recall

    config.set_setting(conn, "timezone", "Asia/Ho_Chi_Minh")
    conn.commit()
    hcm = ZoneInfo("Asia/Ho_Chi_Minh")
    fake_llm.override = {
        "summary": "User lives in Hanoi.",
        "category": "personal",
        "facts": [
            {
                "text": "User lives in Hanoi.",
                "subject": "user",
                "predicate": "lives_in",
                "object": "Hanoi",
                "network": "world",
                "confidence": 0.9,
            }
        ],
        "entities": [],
    }
    r1 = retain(conn, [{"text": "I live in Hanoi.", "ts": "2026-01-01"}], embedder=fake_embedder, llm=fake_llm)
    fake_llm.override = {
        "summary": "User lives in Saigon.",
        "category": "personal",
        "facts": [
            {
                "text": "User lives in Saigon.",
                "subject": "user",
                "predicate": "lives_in",
                "object": "Saigon",
                "network": "world",
                "confidence": 0.9,
                "op": "update",
                "target_id": f"fact:{r1['fact_ids'][0]}",
            }
        ],
        "entities": [],
    }
    r2 = retain(conn, [{"text": "I live in Saigon.", "ts": "2026-06-01"}], embedder=fake_embedder, llm=fake_llm)
    old_as_of = db.parse_ts("2026-03-01", tz=hcm)
    res_old = recall(conn, "User lives in Hanoi", embedder=fake_embedder, reranker=None, use_decision=False, as_of=old_as_of, abstain_gate=False)
    old_texts = " ".join(it["text"] for it in res_old["items"])
    assert "Hanoi" in old_texts and "Saigon" not in old_texts
    new_as_of = db.parse_ts("2026-07-01", tz=hcm)
    res_new = recall(conn, "User lives in Saigon", embedder=fake_embedder, reranker=None, use_decision=False, as_of=new_as_of, abstain_gate=False)
    new_texts = " ".join(it["text"] for it in res_new["items"])
    assert "Saigon" in new_texts and "Hanoi" not in new_texts
    assert conn.execute("SELECT valid_to FROM summaries WHERE id=?", (r1["summary_id"],)).fetchone()[0] == db.parse_ts("2026-06-01", tz=hcm)
    assert conn.execute("SELECT valid_from FROM summaries WHERE id=?", (r2["summary_id"],)).fetchone()[0] == db.parse_ts("2026-06-01", tz=hcm)


def test_cli_config_set_timezone_validates(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AESTHEZY_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("aesthezy.config.load_file_config", lambda: {})
    dbp = tmp_path / "tz.db"
    assert cli.main(["--db", str(dbp), "init", "--no-input"]) == 0
    capsys.readouterr()
    assert cli.main(["--db", str(dbp), "config", "set", "timezone", "Asia/Ho_Chi_Minh"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"key": "timezone", "value": "Asia/Ho_Chi_Minh"}
    assert cli.main(["--db", str(dbp), "config", "set", "timezone", "Not/AZone"]) == 1
    capsys.readouterr()
    assert cli.main(["--db", str(dbp), "config", "get", "timezone"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"key": "timezone", "value": "Asia/Ho_Chi_Minh"}
