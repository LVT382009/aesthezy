from __future__ import annotations

import pytest

from aesthezy import config, db, doctor, trust
from aesthezy.recall import recall
from aesthezy.retain import retain


def _fact(text: str, *, op: str = "add", target_id=None, confidence: float = 0.9, predicate: str = "lives_in", obj: str = "Hanoi"):
    item = {
        "text": text,
        "subject": "user",
        "predicate": predicate,
        "object": obj,
        "network": "world",
        "confidence": confidence,
        "op": op,
    }
    if target_id is not None:
        item["target_id"] = target_id
    return item


def _override(summary: str, facts: list[dict]):
    return {"summary": summary, "category": "personal", "facts": facts, "entities": []}


def _seed_hanoi(conn, fake_embedder, fake_llm):
    fake_llm.override = _override("User lives in Hanoi.", [_fact("User lives in Hanoi.")])
    res = retain(conn, [{"text": "I live in Hanoi."}], embedder=fake_embedder, llm=fake_llm)
    return res["fact_ids"][0], res["summary_id"]


def test_review_updates_quarantines_update_until_approved(conn, fake_embedder, fake_llm):
    config.set_setting(conn, "retain.review_updates", True)
    conn.commit()
    old_fid, old_sid = _seed_hanoi(conn, fake_embedder, fake_llm)
    fake_llm.override = _override(
        "User lives in Saigon.",
        [_fact("User lives in Saigon.", op="update", target_id=f"fact:{old_fid}", obj="Saigon")],
    )
    res = retain(conn, [{"text": "I moved to Saigon."}], embedder=fake_embedder, llm=fake_llm)
    new_fid = res["fact_ids"][0]
    new_sid = res["summary_id"]
    assert res["review_pending_fact_ids"] == [new_fid]
    assert conn.execute("SELECT status, trust FROM facts WHERE id=?", (old_fid,)).fetchone()[:] == ("active", "trusted")
    assert conn.execute("SELECT status, trust FROM facts WHERE id=?", (new_fid,)).fetchone()[:] == ("quarantined", "quarantined")
    assert conn.execute("SELECT status, trust FROM summaries WHERE id=?", (old_sid,)).fetchone()[:] == ("active", "trusted")
    assert conn.execute("SELECT status, trust FROM summaries WHERE id=?", (new_sid,)).fetchone()[:] == ("quarantined", "quarantined")
    pending = conn.execute("SELECT * FROM pending_reviews WHERE fact_id=?", (new_fid,)).fetchone()
    assert pending["status"] == "pending" and pending["old_fact_id"] == old_fid and pending["reason"] == "review_updates"
    items = trust.review_list(conn)
    assert any(i["type"] == "fact" and i["id"] == new_fid and i.get("pending_review") == "review_updates" for i in items)

    with conn:
        out = trust.review_approve(conn, "fact", new_fid)
    assert out["trust"] == "trusted" and out["status"] == "active"
    assert conn.execute("SELECT status, trust FROM facts WHERE id=?", (new_fid,)).fetchone()[:] == ("active", "trusted")
    old = conn.execute("SELECT status, superseded_by, valid_to FROM facts WHERE id=?", (old_fid,)).fetchone()
    assert old["status"] == "superseded" and old["superseded_by"] == new_fid and old["valid_to"] is not None
    assert conn.execute("SELECT status FROM summaries WHERE id=?", (old_sid,)).fetchone()[0] == "superseded"
    assert conn.execute("SELECT status, trust FROM summaries WHERE id=?", (new_sid,)).fetchone()[:] == ("active", "trusted")
    assert conn.execute("SELECT status FROM pending_reviews WHERE fact_id=?", (new_fid,)).fetchone()[0] == "approved"
    packet = recall(conn, "User lives in Saigon", embedder=fake_embedder, reranker=None, use_decision=False, abstain_gate=False)
    texts = " ".join(it["text"] for it in packet["items"])
    assert "Saigon" in texts and "Hanoi" not in texts


def test_review_updates_reject_keeps_old_memory(conn, fake_embedder, fake_llm):
    config.set_setting(conn, "retain.review_updates", True)
    conn.commit()
    old_fid, old_sid = _seed_hanoi(conn, fake_embedder, fake_llm)
    fake_llm.override = _override(
        "User lives in Saigon.",
        [_fact("User lives in Saigon.", op="update", target_id=f"fact:{old_fid}", obj="Saigon")],
    )
    res = retain(conn, [{"text": "I moved to Saigon."}], embedder=fake_embedder, llm=fake_llm)
    new_fid = res["fact_ids"][0]
    new_sid = res["summary_id"]
    with conn:
        out = trust.review_reject(conn, "fact", new_fid)
    assert out["status"] == "retracted"
    assert conn.execute("SELECT status FROM facts WHERE id=?", (new_fid,)).fetchone()[0] == "retracted"
    assert conn.execute("SELECT status FROM summaries WHERE id=?", (new_sid,)).fetchone()[0] == "retracted"
    assert conn.execute("SELECT status FROM facts WHERE id=?", (old_fid,)).fetchone()[0] == "active"
    assert conn.execute("SELECT status FROM summaries WHERE id=?", (old_sid,)).fetchone()[0] == "active"
    assert conn.execute("SELECT status FROM pending_reviews WHERE fact_id=?", (new_fid,)).fetchone()[0] == "rejected"


def test_low_confidence_update_goes_to_review(conn, fake_embedder, fake_llm):
    config.set_setting(conn, "retain.update_min_confidence", 0.95)
    conn.commit()
    old_fid, _ = _seed_hanoi(conn, fake_embedder, fake_llm)
    fake_llm.override = _override(
        "User lives in Saigon.",
        [_fact("User lives in Saigon.", op="update", target_id=f"fact:{old_fid}", obj="Saigon", confidence=0.5)],
    )
    res = retain(conn, [{"text": "Maybe I moved to Saigon."}], embedder=fake_embedder, llm=fake_llm)
    new_fid = res["fact_ids"][0]
    assert res["review_pending_fact_ids"] == [new_fid]
    assert conn.execute("SELECT status FROM facts WHERE id=?", (old_fid,)).fetchone()[0] == "active"
    pending = conn.execute("SELECT reason FROM pending_reviews WHERE fact_id=?", (new_fid,)).fetchone()
    assert pending["reason"] == "low_confidence"


def test_review_merge_keeps_old_text_until_approved(conn, fake_embedder, fake_llm):
    config.set_setting(conn, "retain.review_updates", True)
    conn.commit()
    old_fid, _ = _seed_hanoi(conn, fake_embedder, fake_llm)
    fake_llm.override = _override(
        "User lives in Hanoi and works on Aesthezy.",
        [_fact("User lives in Hanoi and works on Aesthezy.", op="merge", target_id=f"fact:{old_fid}")],
    )
    res = retain(conn, [{"text": "I live in Hanoi and work on Aesthezy."}], embedder=fake_embedder, llm=fake_llm)
    new_fid = res["fact_ids"][0]
    assert conn.execute("SELECT text FROM facts WHERE id=?", (old_fid,)).fetchone()[0] == "User lives in Hanoi."
    assert conn.execute("SELECT status FROM facts WHERE id=?", (new_fid,)).fetchone()[0] == "quarantined"
    with conn:
        trust.review_approve(conn, "fact", new_fid)
    assert conn.execute("SELECT status FROM facts WHERE id=?", (old_fid,)).fetchone()[0] == "superseded"
    assert "Aesthezy" in conn.execute("SELECT text FROM facts WHERE id=?", (new_fid,)).fetchone()[0]


def test_undo_pending_review_removes_pending_rows(conn, fake_embedder, fake_llm):
    from aesthezy import undo

    config.set_setting(conn, "retain.review_updates", True)
    conn.commit()
    old_fid, old_sid = _seed_hanoi(conn, fake_embedder, fake_llm)
    fake_llm.override = _override(
        "User lives in Saigon.",
        [_fact("User lives in Saigon.", op="update", target_id=f"fact:{old_fid}", obj="Saigon")],
    )
    res = retain(conn, [{"text": "I moved to Saigon."}], embedder=fake_embedder, llm=fake_llm)
    new_fid = res["fact_ids"][0]
    assert conn.execute("SELECT count(*) FROM pending_reviews WHERE status='pending'").fetchone()[0] == 1
    out = undo.undo_last(conn, embedder=fake_embedder)
    assert out["deleted_facts"] == 1
    assert conn.execute("SELECT count(*) FROM pending_reviews").fetchone()[0] == 0
    assert conn.execute("SELECT status FROM facts WHERE id=?", (old_fid,)).fetchone()[0] == "active"
    assert conn.execute("SELECT status FROM summaries WHERE id=?", (old_sid,)).fetchone()[0] == "active"
    assert conn.execute("SELECT count(*) FROM facts WHERE id=?", (new_fid,)).fetchone()[0] == 0


def test_cli_review_pending(tmp_path, monkeypatch, capsys, fake_embedder, fake_llm):
    import json

    from aesthezy import cli

    monkeypatch.setenv("AESTHEZY_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("aesthezy.config.load_file_config", lambda: {})
    dbp = tmp_path / "review.db"
    assert cli.main(["--db", str(dbp), "init", "--no-input"]) == 0
    capsys.readouterr()
    conn = db.connect(dbp)
    config.set_setting(conn, "retain.review_updates", True)
    conn.commit()
    old_fid, _ = _seed_hanoi(conn, fake_embedder, fake_llm)
    fake_llm.override = _override(
        "User lives in Saigon.",
        [_fact("User lives in Saigon.", op="update", target_id=f"fact:{old_fid}", obj="Saigon")],
    )
    res = retain(conn, [{"text": "I moved to Saigon."}], embedder=fake_embedder, llm=fake_llm)
    new_fid = res["fact_ids"][0]
    conn.close()
    assert cli.main(["--db", str(dbp), "review", "list"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert any(i["type"] == "fact" and i["id"] == new_fid and i.get("pending_review") == "review_updates" for i in out["items"])
    assert cli.main(["--db", str(dbp), "review", "approve", "fact", str(new_fid)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "active"
    conn = db.connect(dbp)
    assert conn.execute("SELECT status FROM facts WHERE id=?", (old_fid,)).fetchone()[0] == "superseded"
    conn.close()


def test_doctor_reports_pending_reviews_and_timezone(tmp_path, monkeypatch, fake_embedder, fake_llm):
    monkeypatch.setenv("AESTHEZY_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("aesthezy.config.load_file_config", lambda: {})
    dbp = tmp_path / "doc.db"
    conn = db.init_db(dbp)
    config.set_setting(conn, "retain.review_updates", True)
    conn.commit()
    old_fid, _ = _seed_hanoi(conn, fake_embedder, fake_llm)
    fake_llm.override = _override(
        "User lives in Saigon.",
        [_fact("User lives in Saigon.", op="update", target_id=f"fact:{old_fid}", obj="Saigon")],
    )
    retain(conn, [{"text": "I moved to Saigon."}], embedder=fake_embedder, llm=fake_llm)
    conn.close()
    res = doctor.run_doctor(dbp, ping=False, offline=True)
    assert res["user_version"] == db.SCHEMA_VERSION
    assert res["timezone"] == "UTC"
    assert res["counts"]["pending_reviews"] == 1
    assert res["retain"]["review_updates"] is True
    assert any("pending review" in w for w in res["warnings"])


def test_review_approve_summary_promotes_linked_fact(conn, fake_embedder, fake_llm):
    config.set_setting(conn, "retain.review_updates", True)
    conn.commit()
    old_fid, old_sid = _seed_hanoi(conn, fake_embedder, fake_llm)
    fake_llm.override = _override(
        "User lives in Saigon.",
        [_fact("User lives in Saigon.", op="update", target_id=f"fact:{old_fid}", obj="Saigon")],
    )
    res = retain(conn, [{"text": "I moved to Saigon."}], embedder=fake_embedder, llm=fake_llm)
    new_fid = res["fact_ids"][0]
    new_sid = res["summary_id"]
    with conn:
        trust.review_approve(conn, "summary", new_sid)
    assert conn.execute("SELECT status, trust FROM facts WHERE id=?", (new_fid,)).fetchone()[:] == ("active", "trusted")
    assert conn.execute("SELECT status FROM facts WHERE id=?", (old_fid,)).fetchone()[0] == "superseded"
    assert conn.execute("SELECT status FROM summaries WHERE id=?", (old_sid,)).fetchone()[0] == "superseded"
    assert conn.execute("SELECT status FROM pending_reviews WHERE fact_id=?", (new_fid,)).fetchone()[0] == "approved"
