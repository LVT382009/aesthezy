from __future__ import annotations

import numpy as np
import pytest

from aesthezy import index


def _insert_fact(conn, text, h):
    conn.execute(
        "INSERT INTO facts(bank_id, network, category, text, content_hash, created_at, updated_at) VALUES ('default','world','other',?,?,1,1)",
        (text, h),
    )
    return int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])


def test_upsert_search_delete(conn, fake_embedder):
    v1 = fake_embedder.encode(["python bug error"])[0]
    v2 = fake_embedder.encode(["dark mode theme"])[0]
    f1 = _insert_fact(conn, "python bug error", "h1")
    f2 = _insert_fact(conn, "dark mode theme", "h2")
    index.upsert_fact(conn, f1, "default", v1)
    index.upsert_fact(conn, f2, "default", v2)
    res = index.search_facts(conn, "default", v1, k=5)
    assert res[0][0] == f1
    assert res[0][1] < 0.01
    index.delete_fact(conn, f1)
    res2 = index.search_facts(conn, "default", v1, k=5)
    assert [r[0] for r in res2] == [f2]


def test_bank_filter(conn, fake_embedder):
    v = fake_embedder.encode(["hello"])[0]
    f1 = _insert_fact(conn, "hello", "h1")
    index.upsert_fact(conn, f1, "default", v)
    assert index.search_facts(conn, "other-bank", v, k=5) == []
    assert len(index.search_facts(conn, "default", v, k=5)) == 1


def test_rebuild_from_embeddings(conn, fake_embedder):
    v = fake_embedder.encode(["hello world"])[0]
    f1 = _insert_fact(conn, "hello world", "h1")
    index.store_embedding(conn, "fact", f1, fake_embedder.model_id, v, 1)
    conn.execute("DELETE FROM vec_facts_fast")
    assert index.counts(conn)["vec_facts_fast"] == 0
    out = index.rebuild(conn, fake_embedder.model_id)
    assert out["facts"] == 1
    assert index.counts(conn)["vec_facts_fast"] == 1


def test_reembed_rebuilds_all_vectors(conn, fake_embedder):
    f1 = _insert_fact(conn, "hello world", "h1")
    conn.execute(
        "INSERT INTO summaries(bank_id, scope, category, text, content_hash, created_at, updated_at) "
        "VALUES ('default','window','other','summary text','hs',1,1)"
    )
    sid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    assert index.needs_reembed(conn, fake_embedder.model_id) is True
    out = index.reembed(conn, embedder=fake_embedder)
    assert out["model"] == fake_embedder.model_id
    assert out["facts"] == 1
    assert out["summaries"] == 1
    assert out["indexed"]["facts"] == 1
    assert out["indexed"]["summaries"] == 1
    assert index.needs_reembed(conn, fake_embedder.model_id) is False
    assert index.active_model(conn) == fake_embedder.model_id
    assert index.search_facts(conn, "default", fake_embedder.encode(["hello world"])[0], k=5)[0][0] == f1
    assert index.search_summaries(conn, "default", fake_embedder.encode(["summary text"])[0], k=5)[0][0] == sid


def test_ensure_model_rejects_mismatch(conn, fake_embedder):
    f1 = _insert_fact(conn, "hello world", "h1")
    index.store_embedding(conn, "fact", f1, "other-model", fake_embedder.encode(["hello world"])[0], 1)
    with pytest.raises(RuntimeError, match="reindex --reembed"):
        index.ensure_model(conn, fake_embedder.model_id)


def test_summary_vectors(conn, fake_embedder):
    v = fake_embedder.encode(["summary text"])[0]
    conn.execute("INSERT INTO summaries(bank_id, scope, category, text, content_hash, created_at, updated_at) VALUES ('default','window','other','summary text','h',1,1)")
    sid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    index.upsert_summary(conn, sid, "default", v)
    res = index.search_summaries(conn, "default", v, k=3)
    assert res[0][0] == sid
    index.delete_summary(conn, sid)
    assert index.search_summaries(conn, "default", v, k=3) == []


def test_usearch_optional_backend(conn, fake_embedder):
    import pytest

    pytest.importorskip("usearch")
    from aesthezy import config

    config.set_setting(conn, "vector.backend", "usearch")
    conn.commit()
    v1 = fake_embedder.encode(["python bug error"])[0]
    v2 = fake_embedder.encode(["dark mode theme"])[0]
    f1 = _insert_fact(conn, "python bug error", "h1")
    f2 = _insert_fact(conn, "dark mode theme", "h2")
    index.store_embedding(conn, "fact", f1, fake_embedder.model_id, v1, 1)
    index.store_embedding(conn, "fact", f2, fake_embedder.model_id, v2, 1)
    index.upsert_fact(conn, f1, "default", v1)
    index.upsert_fact(conn, f2, "default", v2)
    res = index.search_facts(conn, "default", v1, k=5)
    assert res[0][0] == f1
    assert res[0][1] < 0.01
    assert index.search_facts(conn, "other-bank", v1, k=5) == []
    index.delete_fact(conn, f1)
    res2 = index.search_facts(conn, "default", v1, k=5)
    assert [r[0] for r in res2] == [f2]
    out = index.rebuild(conn, fake_embedder.model_id)
    assert out["facts"] == 2
    assert index.counts(conn)["vec_facts_fast"] == 2
