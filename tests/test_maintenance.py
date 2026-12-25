from __future__ import annotations

from aesthezy import db, maintenance


def test_cleanup_prunes_old_rows(conn):
    now = db.now_ts()
    old = now - 100 * 86400
    conn.execute("INSERT INTO audit_log(ts, action) VALUES (?, 'old')", (old,))
    conn.execute(
        "INSERT INTO llm_cache(key, model, prompt_hash, input_hash, output, created_at) VALUES ('k','m','p','i','{}',?)",
        (old,),
    )
    conn.execute("INSERT INTO tombstones(target_type, target_id, forgotten_at) VALUES ('fact','1',?)", (old,))
    conn.execute("INSERT INTO audit_log(ts, action) VALUES (?, 'new')", (now,))
    conn.commit()
    res = maintenance.cleanup(conn, audit_days=90, cache_days=30, tombstone_days=90)
    assert res == {
        "audit_deleted": 1,
        "cache_deleted": 1,
        "tombstone_deleted": 1,
        "revision_deleted": 0,
        "pending_deleted": 0,
        "vacuum": False,
    }
    assert conn.execute("SELECT count(*) FROM audit_log WHERE action='old'").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM audit_log WHERE action='new'").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM audit_log WHERE action='cleanup'").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM llm_cache").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM tombstones").fetchone()[0] == 0


def test_cleanup_prunes_revisions_and_resolved_pending(conn):
    now = db.now_ts()
    old = now - 100 * 86400
    cur = conn.execute(
        "INSERT INTO facts(bank_id, network, category, text, content_hash, created_at, updated_at) "
        "VALUES ('default','world','other','x','h',?,?)",
        (old, old),
    )
    fid = int(cur.lastrowid)
    conn.execute(
        "INSERT INTO fact_revisions(fact_id, text, content_hash, replaced_at) VALUES (?,?,?,?)",
        (fid, "old", "h", old),
    )
    conn.execute(
        "INSERT INTO pending_reviews(bank_id, fact_id, status, created_at, resolved_at) VALUES ('default', ?, 'approved', ?, ?)",
        (fid, old, old),
    )
    conn.execute(
        "INSERT INTO pending_reviews(bank_id, fact_id, status, created_at) VALUES ('default', ?, 'pending', ?)",
        (fid, now),
    )
    conn.commit()
    res = maintenance.cleanup(conn, revision_days=30, pending_days=30)
    assert res["revision_deleted"] == 1
    assert res["pending_deleted"] == 1
    assert conn.execute("SELECT count(*) FROM fact_revisions").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM pending_reviews").fetchone()[0] == 1
