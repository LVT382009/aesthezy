from __future__ import annotations

import sqlite3

from aesthezy import db, index


def test_init_creates_expected_tables(conn):
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for t in ("settings", "banks", "sources", "facts", "summaries", "entities", "fact_entities", "edges", "embeddings", "fts_facts", "fts_summaries", "vec_facts_fast", "vec_summaries_fast", "audit_log", "tombstones", "redactions", "llm_cache"):
        assert t in tables, t


def test_no_raw_text_tables(conn):
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "events" not in tables
    assert "chunks" not in tables
    assert "fts_chunks" not in tables
    assert "vec_chunks_fast" not in tables
    assert "jobs" not in tables


def test_sources_has_no_content_column(conn):
    cols = {r[1] for r in conn.execute("PRAGMA table_info(sources)")}
    assert "content" not in cols
    assert "text" not in cols
    assert {"content_hash", "ts", "actor", "kind", "session_id", "trust", "meta"} <= cols


def test_init_idempotent(tmp_path):
    p = tmp_path / "idem.db"
    c1 = db.init_db(p)
    c1.close()
    c2 = db.init_db(p)
    n = c2.execute("SELECT count(*) FROM banks").fetchone()[0]
    assert n == 1
    c2.close()


def test_vec0_roundtrip(conn):
    import numpy as np

    v = np.zeros(256, dtype=np.float32)
    v[0] = 1.0
    conn.execute("INSERT INTO facts(bank_id, network, category, text, content_hash, created_at, updated_at) VALUES ('default','world','other','x','h',1,1)")
    fid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    index.upsert_fact(conn, fid, "default", v)
    res = index.search_facts(conn, "default", v, k=5)
    assert res and res[0][0] == fid
    index.delete_fact(conn, fid)
    assert index.search_facts(conn, "default", v, k=5) == []


def test_fts_triggers(conn):
    conn.execute("INSERT INTO facts(bank_id, network, category, text, content_hash, created_at, updated_at) VALUES ('default','world','other','hello world', 'h1', 1, 1)")
    fid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    rows = conn.execute("SELECT rowid FROM fts_facts WHERE fts_facts MATCH 'hello'").fetchall()
    assert [r[0] for r in rows] == [fid]
    conn.execute("DELETE FROM facts WHERE id=?", (fid,))
    rows = conn.execute("SELECT rowid FROM fts_facts WHERE fts_facts MATCH 'hello'").fetchall()
    assert rows == []


def test_sqlite_vec_loaded(conn):
    assert conn.execute("SELECT vec_version()").fetchone()[0].startswith("v0.1")
