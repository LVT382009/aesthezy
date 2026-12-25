from __future__ import annotations

from aesthezy import index
from aesthezy.forget import forget, verify_forget
from aesthezy.retain import retain


def _retain(conn, payload, embedder, llm, **kw):
    return retain(conn, payload, embedder=embedder, llm=llm, **kw)


def test_forget_fact_hard_delete_and_verify(conn, fake_embedder, fake_llm, tmp_path):
    fake_llm.override = {
        "summary": "A short note about the user's project.",
        "category": "project_context",
        "facts": [{"text": "The secret codename is Zephyr-Lantern-77.", "network": "world", "confidence": 0.9}],
        "entities": [],
    }
    res = _retain(conn, "The secret codename is Zephyr-Lantern-77.", fake_embedder, fake_llm)
    fid = res["fact_ids"][0]
    text = conn.execute("SELECT text FROM facts WHERE id=?", (fid,)).fetchone()[0]
    out = forget(conn, tmp_path / "test.db", fact_id=fid, verify=True)
    assert out["deleted_facts"] == 1
    assert out["clean"] is True
    assert out["verify"]["clean"] is True
    assert conn.execute("SELECT count(*) FROM facts WHERE id=?", (fid,)).fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM vec_facts_fast WHERE fact_id=?", (fid,)).fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM embeddings WHERE owner_type='fact' AND owner_id=?", (fid,)).fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM tombstones WHERE target_type='fact' AND target_id=?", (str(fid),)).fetchone()[0] == 1
    db_bytes = (tmp_path / "test.db").read_bytes()
    assert text.encode("utf-8") not in db_bytes
    audit = conn.execute("SELECT * FROM audit_log WHERE action='forget'").fetchone()
    assert audit is not None


def test_forget_summary_cascades_sources(conn, fake_embedder, fake_llm, tmp_path):
    res = _retain(conn, [{"text": "I prefer dark mode and Python 3.12.", "session_id": "s1"}], fake_embedder, fake_llm)
    sid = res["summary_id"]
    out = forget(conn, tmp_path / "test.db", session="s1", verify=True)
    assert out["deleted_summaries"] == 1
    assert out["deleted_facts"] == len(res["fact_ids"])
    assert out["clean"] is True
    assert conn.execute("SELECT count(*) FROM summaries WHERE id=?", (sid,)).fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM vec_summaries_fast WHERE summary_id=?", (sid,)).fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM sources").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM redactions").fetchone()[0] == 0


def test_forget_by_entity(conn, fake_embedder, fake_llm, tmp_path):
    fake_llm.override = {
        "summary": "User uses Python and SQLite.",
        "category": "coding",
        "facts": [
            {"text": "User uses Python 3.12.", "subject": "user", "predicate": "uses", "object": "Python", "network": "world", "confidence": 0.9},
            {"text": "User uses SQLite.", "subject": "user", "predicate": "uses", "object": "SQLite", "network": "world", "confidence": 0.9},
        ],
        "entities": [{"name": "Python", "type": "tool"}, {"name": "SQLite", "type": "tool"}],
    }
    _retain(conn, "I use Python 3.12 and SQLite.", fake_embedder, fake_llm)
    out = forget(conn, tmp_path / "test.db", entity="Python", verify=True)
    assert out["deleted_facts"] == 1
    assert out["clean"] is True
    remaining = [r[0] for r in conn.execute("SELECT text FROM facts")]
    assert remaining == ["User uses SQLite."]


def test_forget_by_session(conn, fake_embedder, fake_llm, tmp_path):
    _retain(conn, [{"text": "I prefer dark mode.", "session_id": "s1"}], fake_embedder, fake_llm)
    _retain(conn, [{"text": "I prefer light mode.", "session_id": "s2"}], fake_embedder, fake_llm)
    out = forget(conn, tmp_path / "test.db", session="s1", verify=True)
    assert out["deleted_summaries"] == 1
    assert out["deleted_facts"] >= 1
    assert conn.execute("SELECT count(*) FROM summaries WHERE session_id='s1'").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM summaries WHERE session_id='s2'").fetchone()[0] == 1


def test_forget_by_query(conn, fake_embedder, fake_llm, tmp_path):
    _retain(conn, "The bug was ERR_42 in retain.py on 2026-12-24.", fake_embedder, fake_llm)
    _retain(conn, "I prefer dark mode and Python 3.12.", fake_embedder, fake_llm)
    out = forget(conn, tmp_path / "test.db", query="ERR_42 retain.py", verify=True, embedder=fake_embedder)
    assert out["deleted_facts"] >= 1
    assert out["clean"] is True
    remaining = " ".join(r[0] for r in conn.execute("SELECT text FROM facts"))
    assert "ERR_42" not in remaining


def test_forget_dry_run_lists_targets_without_deleting(conn, fake_embedder, fake_llm, tmp_path):
    res = _retain(conn, "I prefer dark mode and Python 3.12.", fake_embedder, fake_llm)
    fid = res["fact_ids"][0]
    out = forget(conn, tmp_path / "test.db", fact_id=fid, dry_run=True)
    assert out["dry_run"] is True
    assert out["fact_ids"] == [fid]
    assert out["deleted_facts"] == 0
    assert conn.execute("SELECT count(*) FROM facts WHERE id=?", (fid,)).fetchone()[0] == 1


def test_verify_forget_detects_present_text(conn, fake_embedder, fake_llm, tmp_path):
    res = _retain(conn, "I prefer dark mode and Python 3.12.", fake_embedder, fake_llm)
    text = conn.execute("SELECT text FROM facts WHERE id=?", (res["fact_ids"][0],)).fetchone()[0]
    out = verify_forget(conn, tmp_path / "test.db", texts=[text], fact_ids={res["fact_ids"][0]})
    assert out["clean"] is False
    assert out["hits"]


def test_forget_by_source_hash(conn, fake_embedder, fake_llm, tmp_path):
    res = _retain(conn, "I prefer dark mode and Python 3.12.", fake_embedder, fake_llm)
    h = conn.execute("SELECT content_hash FROM sources WHERE id=?", (res["sources"][0],)).fetchone()[0]
    out = forget(conn, tmp_path / "test.db", source_hash=h, verify=True)
    assert out["deleted_facts"] == len(res["fact_ids"])
    assert out["deleted_summaries"] == 1
    assert out["clean"] is True


def test_pin_unpin(conn, fake_embedder, fake_llm):
    from aesthezy.recall import pin

    res = _retain(conn, "I prefer dark mode and Python 3.12.", fake_embedder, fake_llm)
    fid = res["fact_ids"][0]
    assert pin(conn, fid, True)["pinned"] is True
    assert conn.execute("SELECT pinned FROM facts WHERE id=?", (fid,)).fetchone()[0] == 1
    assert pin(conn, fid, False)["pinned"] is False
    assert conn.execute("SELECT pinned FROM facts WHERE id=?", (fid,)).fetchone()[0] == 0


def test_forget_superseding_fact_clears_reference(conn, fake_embedder, fake_llm, tmp_path):
    fake_llm.override = {
        "summary": "User lives in Hanoi.",
        "category": "personal",
        "facts": [{"text": "User lives in Hanoi.", "subject": "user", "predicate": "lives_in", "object": "Hanoi", "network": "world", "confidence": 0.9, "op": "add"}],
        "entities": [],
    }
    r1 = _retain(conn, [{"text": "I live in Hanoi.", "ts": "2026-01-01"}], fake_embedder, fake_llm)
    old_id = r1["fact_ids"][0]
    old_sid = r1["summary_id"]
    fake_llm.override = {
        "summary": "User lives in Saigon.",
        "category": "personal",
        "facts": [{"text": "User lives in Saigon.", "subject": "user", "predicate": "lives_in", "object": "Saigon", "network": "world", "confidence": 0.9, "op": "update", "target_id": f"fact:{old_id}"}],
        "entities": [],
    }
    r2 = _retain(conn, [{"text": "I live in Saigon.", "ts": "2026-06-01"}], fake_embedder, fake_llm)
    new_id = r2["fact_ids"][0]
    new_sid = r2["summary_id"]
    out = forget(conn, tmp_path / "test.db", fact_id=new_id, summary_id=new_sid, verify=True)
    assert out["deleted_facts"] == 1 and out["deleted_summaries"] == 1
    assert out["clean"] is True
    assert conn.execute("SELECT superseded_by FROM facts WHERE id=?", (old_id,)).fetchone()[0] is None
    assert conn.execute("SELECT superseded_by FROM summaries WHERE id=?", (old_sid,)).fetchone()[0] is None


def test_forget_requires_selector(conn, tmp_path):
    try:
        forget(conn, tmp_path / "test.db")
        assert False, "expected ValueError"
    except ValueError:
        pass
