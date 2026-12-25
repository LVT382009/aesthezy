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
        "vacuum": False,
    }
    assert conn.execute("SELECT count(*) FROM audit_log WHERE action='old'").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM audit_log WHERE action='new'").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM audit_log WHERE action='cleanup'").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM llm_cache").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM tombstones").fetchone()[0] == 0
