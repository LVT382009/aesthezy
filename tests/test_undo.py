from __future__ import annotations

import json

import pytest

from aesthezy import Memory, cli, db, undo
from aesthezy.recall import recall
from aesthezy.retain import retain


def _fact(text: str, subject: str = "user", predicate: str = "prefers", obj: str = "dark mode", op: str = "add", target_id=None):
    item = {
        "text": text,
        "subject": subject,
        "predicate": predicate,
        "object": obj,
        "network": "opinion",
        "confidence": 0.9,
        "op": op,
    }
    if target_id is not None:
        item["target_id"] = target_id
    return item


def _override(summary: str, facts: list[dict], category: str = "preferences"):
    return {"summary": summary, "category": category, "facts": facts, "entities": []}


def test_undo_add_removes_created_rows_and_sources(conn, fake_embedder, fake_llm):
    fake_llm.override = _override("User prefers dark mode.", [_fact("User prefers dark mode.")])
    res = retain(conn, [{"text": "I prefer dark mode."}], embedder=fake_embedder, llm=fake_llm)
    assert res["retain_op_id"] is not None
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM summaries").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM sources").fetchone()[0] == 1

    out = undo.undo_last(conn, embedder=fake_embedder)
    assert out["deleted_facts"] == 1
    assert out["deleted_summaries"] == 1
    assert out["deleted_sources"] == 1
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM summaries").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM sources").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM embeddings").fetchone()[0] == 0
    assert conn.execute("SELECT undone FROM retain_ops ORDER BY id DESC LIMIT 1").fetchone()[0] == 1
    with pytest.raises(ValueError, match="nothing to undo"):
        undo.undo_last(conn, embedder=fake_embedder)


def test_undo_update_restores_old_fact_and_summary(conn, fake_embedder, fake_llm):
    fake_llm.override = _override(
        "User lives in Hanoi.",
        [_fact("User lives in Hanoi.", predicate="lives_in", obj="Hanoi")],
        category="personal",
    )
    r1 = retain(conn, [{"text": "I live in Hanoi."}], embedder=fake_embedder, llm=fake_llm)
    old_fid = r1["fact_ids"][0]
    old_sid = r1["summary_id"]
    fake_llm.override = _override(
        "User lives in Saigon.",
        [_fact("User lives in Saigon.", predicate="lives_in", obj="Saigon", op="update", target_id=f"fact:{old_fid}")],
        category="personal",
    )
    r2 = retain(conn, [{"text": "I live in Saigon now."}], embedder=fake_embedder, llm=fake_llm)
    assert r2["superseded_fact_ids"] == [old_fid]
    assert conn.execute("SELECT status FROM facts WHERE id=?", (old_fid,)).fetchone()[0] == "superseded"
    assert conn.execute("SELECT status FROM summaries WHERE id=?", (old_sid,)).fetchone()[0] == "superseded"

    out = undo.undo_last(conn, embedder=fake_embedder)
    assert out["deleted_facts"] == 1
    assert out["deleted_summaries"] == 1
    assert out["restored_facts"] == 1
    assert out["restored_summaries"] == 1
    old = conn.execute("SELECT * FROM facts WHERE id=?", (old_fid,)).fetchone()
    assert old["status"] == "active"
    assert old["superseded_by"] is None
    assert old["invalidated_at"] is None
    assert old["valid_to"] is None
    assert conn.execute("SELECT status FROM summaries WHERE id=?", (old_sid,)).fetchone()[0] == "active"
    assert conn.execute("SELECT count(*) FROM facts WHERE id=?", (r2["fact_ids"][0],)).fetchone()[0] == 0
    res = recall(conn, "User lives in Hanoi", embedder=fake_embedder, reranker=None, use_decision=False, abstain_gate=False)
    assert "Hanoi" in " ".join(it["text"] for it in res["items"])
    assert "Saigon" not in " ".join(it["text"] for it in res["items"])


def test_undo_merge_restores_rewritten_text_and_embedding(conn, fake_embedder, fake_llm):
    fake_llm.override = _override("User prefers dark mode.", [_fact("User prefers dark mode.")])
    r1 = retain(conn, [{"text": "I prefer dark mode."}], embedder=fake_embedder, llm=fake_llm)
    fid = r1["fact_ids"][0]
    fake_llm.override = _override(
        "User prefers dark mode and Python 3.12.",
        [_fact("User prefers dark mode and Python 3.12.", op="merge", target_id=f"fact:{fid}")],
    )
    r2 = retain(conn, [{"text": "I prefer dark mode and Python 3.12."}], embedder=fake_embedder, llm=fake_llm)
    assert r2["merged_fact_ids"] == [fid]
    assert "Python 3.12" in conn.execute("SELECT text FROM facts WHERE id=?", (fid,)).fetchone()[0]
    assert conn.execute("SELECT count(*) FROM fact_revisions WHERE fact_id=?", (fid,)).fetchone()[0] == 1

    out = undo.undo_last(conn, embedder=fake_embedder)
    assert out["restored_facts"] == 1
    assert conn.execute("SELECT text FROM facts WHERE id=?", (fid,)).fetchone()[0] == "User prefers dark mode."
    assert conn.execute("SELECT count(*) FROM fact_revisions WHERE fact_id=?", (fid,)).fetchone()[0] == 0
    res = recall(conn, "dark mode", embedder=fake_embedder, reranker=None, use_decision=False)
    assert any("dark mode" in it["text"] for it in res["items"])


def test_undo_skip_upgrade_restores_trust(conn, fake_embedder, fake_llm):
    fake_llm.override = _override("User prefers dark mode.", [_fact("User prefers dark mode.")])
    r1 = retain(conn, [{"text": "I prefer dark mode.", "trust": "untrusted"}], embedder=fake_embedder, llm=fake_llm)
    fid = r1["fact_ids"][0]
    assert conn.execute("SELECT trust FROM facts WHERE id=?", (fid,)).fetchone()[0] == "untrusted"
    fake_llm.override = _override(
        "User prefers dark mode.",
        [_fact("User prefers dark mode.", op="skip", target_id=f"fact:{fid}")],
    )
    retain(conn, [{"text": "I really prefer dark mode."}], embedder=fake_embedder, llm=fake_llm)
    assert conn.execute("SELECT trust FROM facts WHERE id=?", (fid,)).fetchone()[0] == "trusted"
    undo.undo_last(conn, embedder=fake_embedder)
    row = conn.execute("SELECT trust, status FROM facts WHERE id=?", (fid,)).fetchone()
    assert row["trust"] == "untrusted"
    assert row["status"] == "active"


def test_forget_purges_fact_revisions(conn, fake_embedder, fake_llm):
    fake_llm.override = _override("User prefers dark mode.", [_fact("User prefers dark mode.")])
    r1 = retain(conn, [{"text": "I prefer dark mode."}], embedder=fake_embedder, llm=fake_llm)
    fid = r1["fact_ids"][0]
    fake_llm.override = _override(
        "User prefers dark mode and Python 3.12.",
        [_fact("User prefers dark mode and Python 3.12.", op="merge", target_id=f"fact:{fid}")],
    )
    retain(conn, [{"text": "I prefer dark mode and Python 3.12."}], embedder=fake_embedder, llm=fake_llm)
    assert conn.execute("SELECT count(*) FROM fact_revisions").fetchone()[0] == 1
    from aesthezy.forget import forget

    forget(conn, ":memory:", fact_id=fid, embedder=fake_embedder, verify=False)
    assert conn.execute("SELECT count(*) FROM fact_revisions").fetchone()[0] == 0


def test_memory_undo(tmp_path, monkeypatch, fake_embedder, fake_llm):
    monkeypatch.setenv("AESTHEZY_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("aesthezy.config.load_file_config", lambda: {})
    m = Memory(tmp_path / "mem.db")
    fake_llm.override = _override("User prefers dark mode.", [_fact("User prefers dark mode.")])
    m.retain([{"text": "I prefer dark mode."}], embedder=fake_embedder, llm=fake_llm)
    out = m.undo(embedder=fake_embedder)
    assert out["deleted_facts"] == 1
    assert m.conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 0
    m.close()


def test_cli_undo(tmp_path, monkeypatch, capsys, fake_embedder, fake_llm):
    monkeypatch.setenv("AESTHEZY_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("aesthezy.config.load_file_config", lambda: {})
    dbp = tmp_path / "undo.db"
    assert cli.main(["--db", str(dbp), "init", "--no-input"]) == 0
    capsys.readouterr()
    conn = db.connect(dbp)
    fake_llm.override = _override("User prefers dark mode.", [_fact("User prefers dark mode.")])
    retain(conn, [{"text": "I prefer dark mode."}], embedder=fake_embedder, llm=fake_llm)
    conn.close()
    assert cli.main(["--db", str(dbp), "undo"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["deleted_facts"] == 1
    assert cli.main(["--db", str(dbp), "undo"]) == 1
    capsys.readouterr()
