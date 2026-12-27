"""Vector index: sqlite-vec vec0 (default) or USearch (optional extra `[usearch]`).
`embeddings` is the source of truth; either backend is rebuildable from it."""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
from typing import Any

import numpy as np


def pack_vec(vec: Any) -> bytes:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    return arr.tobytes()


def unpack_vec(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def get_backend(conn: sqlite3.Connection) -> str:
    row = conn.execute("SELECT value FROM settings WHERE key='vector.backend'").fetchone()
    if row is not None:
        try:
            val = json.loads(row[0])
        except ValueError:
            val = row[0]
        if str(val).lower() == "usearch":
            return "usearch"
    return "sqlite-vec"


def store_embedding(
    conn: sqlite3.Connection, owner_type: str, owner_id: int, model: str, vec: Any, now: int
) -> None:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    conn.execute(
        "INSERT INTO embeddings(owner_type, owner_id, model, dim, vector, created_at) VALUES (?,?,?,?,?,?) "
        "ON CONFLICT(owner_type, owner_id, model) DO UPDATE SET vector=excluded.vector, dim=excluded.dim, created_at=excluded.created_at",
        (owner_type, owner_id, model, int(arr.shape[0]), arr.tobytes(), now),
    )


def load_embedding(conn: sqlite3.Connection, owner_type: str, owner_id: int, model: str) -> np.ndarray | None:
    row = conn.execute(
        "SELECT vector FROM embeddings WHERE owner_type=? AND owner_id=? AND model=?",
        (owner_type, owner_id, model),
    ).fetchone()
    if row is None:
        return None
    return unpack_vec(row[0])


def embedding_coverage(conn: sqlite3.Connection, model_id: str | None = None) -> dict[str, dict[str, Any]]:
    """Return per-model embedding coverage against all facts/summaries."""
    facts_total = int(conn.execute("SELECT count(*) FROM facts").fetchone()[0])
    summaries_total = int(conn.execute("SELECT count(*) FROM summaries").fetchone()[0])
    if model_id is not None:
        models = [model_id]
    else:
        models = [str(r[0]) for r in conn.execute("SELECT DISTINCT model FROM embeddings").fetchall()]
    out: dict[str, dict[str, Any]] = {}
    for m in models:
        hf = int(
            conn.execute(
                "SELECT count(DISTINCT e.owner_id) FROM embeddings e JOIN facts f ON f.id = e.owner_id "
                "WHERE e.owner_type='fact' AND e.model=?",
                (m,),
            ).fetchone()[0]
        )
        hs = int(
            conn.execute(
                "SELECT count(DISTINCT e.owner_id) FROM embeddings e JOIN summaries s ON s.id = e.owner_id "
                "WHERE e.owner_type='summary' AND e.model=?",
                (m,),
            ).fetchone()[0]
        )
        out[m] = {
            "facts": hf,
            "summaries": hs,
            "facts_have": hf,
            "summaries_have": hs,
            "facts_total": facts_total,
            "summaries_total": summaries_total,
            "full": hf >= facts_total and hs >= summaries_total,
        }
    return out


def _sample_vec_rows(conn: sqlite3.Connection, limit: int = 5) -> list[tuple[str, int, np.ndarray]]:
    rows = conn.execute(
        "SELECT fact_id, embedding FROM vec_facts_fast ORDER BY fact_id LIMIT ?", (int(limit),)
    ).fetchall()
    if rows:
        return [("fact", int(r[0]), unpack_vec(r[1])) for r in rows]
    rows = conn.execute(
        "SELECT summary_id, embedding FROM vec_summaries_fast ORDER BY summary_id LIMIT ?", (int(limit),)
    ).fetchall()
    return [("summary", int(r[0]), unpack_vec(r[1])) for r in rows]


def _model_matches_sample(
    conn: sqlite3.Connection, owner_type: str, owner_id: int, vec: np.ndarray, model: str
) -> bool:
    row = conn.execute(
        "SELECT vector FROM embeddings WHERE owner_type=? AND owner_id=? AND model=?",
        (owner_type, owner_id, model),
    ).fetchone()
    if row is None:
        return False
    ev = unpack_vec(row[0])
    if ev.shape != vec.shape:
        return False
    denom = float(np.linalg.norm(vec) * np.linalg.norm(ev))
    if not denom:
        return False
    return float(np.dot(vec, ev) / denom) >= 0.99


def _infer_vec_model(conn: sqlite3.Connection) -> str | None:
    if get_backend(conn) == "usearch":
        rows = conn.execute(
            "SELECT DISTINCT model FROM vector_indexes WHERE model IS NOT NULL AND model != '' AND model != 'unknown'"
        ).fetchall()
        models = [str(r[0]) for r in rows]
        return models[0] if len(models) == 1 else None
    samples = _sample_vec_rows(conn, 5)
    if not samples:
        return None
    models = list(embedding_coverage(conn).keys())
    if not models:
        return None
    matching = set(models)
    for owner_type, oid, vec in samples:
        sample_matches = {
            m for m in models if _model_matches_sample(conn, owner_type, oid, vec, m)
        }
        matching &= sample_matches
        if not matching:
            return None
    return next(iter(matching)) if len(matching) == 1 else None


def _setting_matches_samples(conn: sqlite3.Connection, model: str) -> bool:
    samples = _sample_vec_rows(conn, 5)
    if not samples:
        return False
    return all(_model_matches_sample(conn, owner_type, oid, vec, model) for owner_type, oid, vec in samples)


def vec_index_model(conn: sqlite3.Connection) -> tuple[str | None, str]:
    """Return (model, source) for the vector index; source is settings/inferred/usearch/empty/unknown."""
    if get_backend(conn) == "usearch":
        rows = conn.execute(
            "SELECT DISTINCT model FROM vector_indexes WHERE model IS NOT NULL AND model != '' AND model != 'unknown'"
        ).fetchall()
        models = [str(r[0]) for r in rows]
        if not models:
            return (None, "empty")
        if len(models) == 1:
            return (models[0], "usearch")
        return (None, "unknown")
    vc = counts(conn)
    if int(vc["vec_facts_fast"]) + int(vc["vec_summaries_fast"]) == 0:
        return (None, "empty")
    row = conn.execute("SELECT value FROM settings WHERE key='vector.index_model'").fetchone()
    setting: str | None = None
    if row is not None:
        try:
            val = json.loads(row[0])
        except ValueError:
            val = row[0]
        if val:
            setting = str(val)
    if setting:
        if _setting_matches_samples(conn, setting):
            return (setting, "settings")
        inferred = _infer_vec_model(conn)
        if inferred:
            return (inferred, "inferred")
        emb_total = int(conn.execute("SELECT count(*) FROM embeddings").fetchone()[0])
        if emb_total == 0:
            return (setting, "settings")
        return (None, "unknown")
    inferred = _infer_vec_model(conn)
    if inferred:
        return (inferred, "inferred")
    return (None, "unknown")


# --------------------------------------------------------------------------- sqlite-vec backend

def _vec_upsert(conn: sqlite3.Connection, table: str, id_col: str, oid: int, bank_id: str, vec: Any) -> None:
    conn.execute(f"DELETE FROM {table} WHERE {id_col} = ?", (oid,))
    conn.execute(
        f"INSERT INTO {table}({id_col}, embedding, bank_id) VALUES (?,?,?)",
        (oid, pack_vec(vec), bank_id),
    )


def _vec_search(conn: sqlite3.Connection, table: str, id_col: str, bank_id: str, qvec: Any, k: int) -> list[tuple[int, float]]:
    rows = conn.execute(
        f"SELECT {id_col}, distance FROM {table} WHERE embedding MATCH ? AND k = ? AND bank_id = ?",
        (pack_vec(qvec), int(k), bank_id),
    ).fetchall()
    return [(int(r[0]), float(r[1])) for r in rows]


# --------------------------------------------------------------------------- USearch backend (optional)

def _usearch():
    try:
        from usearch.index import Index  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("USearch backend requires the optional extra: pip install 'aesthezy[usearch]'") from exc
    return Index


def _usearch_load(conn: sqlite3.Connection, name: str, dim: int):
    Index = _usearch()
    idx = Index(ndim=int(dim), metric="cos", dtype="f32")
    row = conn.execute("SELECT blob, dim FROM vector_indexes WHERE name=?", (name,)).fetchone()
    if row is not None and int(row["dim"]) == int(dim):
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".usearch") as tmp:
                tmp.write(row["blob"])
                tmp_path = tmp.name
            idx.load(tmp_path)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
    return idx


def _usearch_save(conn: sqlite3.Connection, name: str, model: str, dim: int, idx: Any, now: int) -> None:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".usearch") as tmp:
            tmp_path = tmp.name
        idx.save(tmp_path)
        with open(tmp_path, "rb") as fh:
            blob = fh.read()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
    try:
        count = int(idx.size)
    except Exception:
        count = int(len(idx))
    conn.execute(
        "INSERT INTO vector_indexes(name, model, dim, count, blob, updated_at) VALUES (?,?,?,?,?,?) "
        "ON CONFLICT(name) DO UPDATE SET model=excluded.model, dim=excluded.dim, count=excluded.count, blob=excluded.blob, updated_at=excluded.updated_at",
        (name, model, int(dim), count, blob, now),
    )


def _usearch_upsert(conn: sqlite3.Connection, kind: str, oid: int, bank_id: str, vec: Any) -> None:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    name = f"{kind}:{bank_id}"
    idx = _usearch_load(conn, name, arr.shape[0])
    try:
        idx.remove(np.array([oid], dtype=np.uint64))
    except Exception:
        pass
    idx.add(np.array([oid], dtype=np.uint64), arr.reshape(1, -1))
    model_row = conn.execute(
        "SELECT model FROM embeddings WHERE owner_type=? AND owner_id=? ORDER BY created_at DESC LIMIT 1",
        ("fact" if kind == "facts" else "summary", oid),
    ).fetchone()
    model = model_row[0] if model_row else "unknown"
    _usearch_save(conn, name, model, arr.shape[0], idx, int(__import__("time").time()))


def _usearch_delete(conn: sqlite3.Connection, kind: str, oid: int, bank_id: str | None) -> None:
    if bank_id is None:
        return
    name = f"{kind}:{bank_id}"
    row = conn.execute("SELECT dim, model FROM vector_indexes WHERE name=?", (name,)).fetchone()
    if row is None:
        return
    idx = _usearch_load(conn, name, int(row["dim"]))
    try:
        idx.remove(np.array([oid], dtype=np.uint64))
    except Exception:
        return
    model = str(row["model"] or "unknown")
    _usearch_save(conn, name, model, int(row["dim"]), idx, int(__import__("time").time()))


def _usearch_search(conn: sqlite3.Connection, kind: str, bank_id: str, qvec: Any, k: int) -> list[tuple[int, float]]:
    name = f"{kind}:{bank_id}"
    row = conn.execute("SELECT dim FROM vector_indexes WHERE name=?", (name,)).fetchone()
    if row is None:
        return []
    arr = np.asarray(qvec, dtype=np.float32).reshape(-1)
    idx = _usearch_load(conn, name, int(row["dim"]))
    try:
        matches = idx.search(arr, int(k))
    except Exception:
        return []
    return [(int(key), float(dist)) for key, dist in zip(matches.keys, matches.distances)]


# --------------------------------------------------------------------------- public API

def _record_index_model(conn: sqlite3.Connection, owner_type: str, owner_id: int) -> None:
    row = conn.execute("SELECT value FROM settings WHERE key='vector.index_model'").fetchone()
    if row is not None:
        return
    m = conn.execute(
        "SELECT model FROM embeddings WHERE owner_type=? AND owner_id=? ORDER BY created_at DESC LIMIT 1",
        (owner_type, owner_id),
    ).fetchone()
    if m is not None:
        from . import config

        config.set_setting(conn, "vector.index_model", str(m[0]))


def upsert_fact(conn: sqlite3.Connection, fact_id: int, bank_id: str, vec: Any) -> None:
    if get_backend(conn) == "usearch":
        _usearch_upsert(conn, "facts", fact_id, bank_id, vec)
    else:
        _vec_upsert(conn, "vec_facts_fast", "fact_id", fact_id, bank_id, vec)
    _record_index_model(conn, "fact", fact_id)


def upsert_summary(conn: sqlite3.Connection, summary_id: int, bank_id: str, vec: Any) -> None:
    if get_backend(conn) == "usearch":
        _usearch_upsert(conn, "summaries", summary_id, bank_id, vec)
    else:
        _vec_upsert(conn, "vec_summaries_fast", "summary_id", summary_id, bank_id, vec)
    _record_index_model(conn, "summary", summary_id)


def delete_fact(conn: sqlite3.Connection, fact_id: int) -> None:
    if get_backend(conn) == "usearch":
        row = conn.execute("SELECT bank_id FROM facts WHERE id=?", (fact_id,)).fetchone()
        _usearch_delete(conn, "facts", fact_id, row["bank_id"] if row else None)
        return
    conn.execute("DELETE FROM vec_facts_fast WHERE fact_id = ?", (fact_id,))


def delete_summary(conn: sqlite3.Connection, summary_id: int) -> None:
    if get_backend(conn) == "usearch":
        row = conn.execute("SELECT bank_id FROM summaries WHERE id=?", (summary_id,)).fetchone()
        _usearch_delete(conn, "summaries", summary_id, row["bank_id"] if row else None)
        return
    conn.execute("DELETE FROM vec_summaries_fast WHERE summary_id = ?", (summary_id,))


def search_facts(conn: sqlite3.Connection, bank_id: str, qvec: Any, k: int = 50) -> list[tuple[int, float]]:
    if get_backend(conn) == "usearch":
        return _usearch_search(conn, "facts", bank_id, qvec, k)
    return _vec_search(conn, "vec_facts_fast", "fact_id", bank_id, qvec, k)


def search_summaries(conn: sqlite3.Connection, bank_id: str, qvec: Any, k: int = 50) -> list[tuple[int, float]]:
    if get_backend(conn) == "usearch":
        return _usearch_search(conn, "summaries", bank_id, qvec, k)
    return _vec_search(conn, "vec_summaries_fast", "summary_id", bank_id, qvec, k)


def counts(conn: sqlite3.Connection) -> dict[str, int]:
    if get_backend(conn) == "usearch":
        facts = conn.execute("SELECT COALESCE(SUM(count),0) FROM vector_indexes WHERE name LIKE 'facts:%'").fetchone()[0]
        summaries = conn.execute("SELECT COALESCE(SUM(count),0) FROM vector_indexes WHERE name LIKE 'summaries:%'").fetchone()[0]
        return {"vec_facts_fast": int(facts), "vec_summaries_fast": int(summaries)}
    facts = conn.execute("SELECT count(*) FROM vec_facts_fast").fetchone()[0]
    summaries = conn.execute("SELECT count(*) FROM vec_summaries_fast").fetchone()[0]
    return {"vec_facts_fast": int(facts), "vec_summaries_fast": int(summaries)}


def active_model(conn: sqlite3.Connection) -> str | None:
    from . import config

    cov = embedding_coverage(conn)
    if not cov:
        return None
    full = [m for m, c in cov.items() if c["full"]]
    pool = [m for m in (full or list(cov)) if cov[m]["facts_have"] + cov[m]["summaries_have"] > 0]
    if not pool:
        return None
    vec_model, _ = vec_index_model(conn)
    if vec_model in pool:
        return vec_model
    try:
        configured = str(config.resolve_embedding_config(conn).get("model") or "")
    except Exception:
        configured = ""
    if configured in pool:
        return configured

    def sort_key(m: str) -> tuple[Any, ...]:
        row = conn.execute("SELECT COALESCE(MAX(created_at), 0) FROM embeddings WHERE model=?", (m,)).fetchone()
        created = int(row[0]) if row else 0
        count = cov[m]["facts_have"] + cov[m]["summaries_have"]
        return (-created, 0 if m == config.EMBEDDING_REMOTE_MODEL else 1, -count, m)

    return sorted(pool, key=sort_key)[0]


def ensure_model(conn: sqlite3.Connection, model_id: str) -> None:
    active = active_model(conn)
    vec_model, vec_source = vec_index_model(conn)
    facts_total = int(conn.execute("SELECT count(*) FROM facts").fetchone()[0])
    summaries_total = int(conn.execute("SELECT count(*) FROM summaries").fetchone()[0])
    vc = counts(conn)
    vec_total = int(vc["vec_facts_fast"]) + int(vc["vec_summaries_fast"])
    if active is None and vec_total == 0:
        return
    if active and active != model_id:
        cov = embedding_coverage(conn, model_id).get(model_id)
        if cov and cov.get("full") and (vec_model is None or vec_model == model_id):
            return
        raise RuntimeError(
            f"Active embeddings use {active}, but current embedding model is {model_id}. "
            "Run: aesthezy reindex --reembed"
        )
    if vec_source == "unknown":
        raise RuntimeError("Vector index model is unknown (mixed or legacy); run: aesthezy reindex --reembed")
    if vec_model and vec_model != model_id:
        raise RuntimeError(
            f"Vector index was built with {vec_model}, but current embedding model is {model_id}. "
            "Run: aesthezy reindex --reembed"
        )
    if active is None and vec_total > 0 and facts_total + summaries_total == 0:
        raise RuntimeError("Vector index has rows but no facts/summaries; run: aesthezy reindex --reembed")
    if facts_total + summaries_total > 0:
        cov = embedding_coverage(conn, model_id).get(model_id)
        if not cov or not cov.get("full"):
            raise RuntimeError(
                f"Embeddings for {model_id} are incomplete ({cov.get('facts', 0) if cov else 0}/{facts_total} facts, "
                f"{cov.get('summaries', 0) if cov else 0}/{summaries_total} summaries); run: aesthezy reindex --reembed"
            )
        if int(vc["vec_facts_fast"]) < facts_total or int(vc["vec_summaries_fast"]) < summaries_total:
            raise RuntimeError(
                f"Vector index for {model_id} is incomplete ({vc['vec_facts_fast']}/{facts_total} facts, "
                f"{vc['vec_summaries_fast']}/{summaries_total} summaries); run: aesthezy reindex --reembed"
            )


def needs_reembed(conn: sqlite3.Connection, model_id: str) -> bool:
    facts = int(conn.execute("SELECT count(*) FROM facts").fetchone()[0])
    summaries = int(conn.execute("SELECT count(*) FROM summaries").fetchone()[0])
    if facts + summaries == 0:
        return False
    cov = embedding_coverage(conn, model_id).get(model_id)
    return not bool(cov and cov.get("full"))


def reembed(
    conn: sqlite3.Connection,
    embedder: Any = None,
    *,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Encode all facts/summaries with the active embedder and rebuild the vector index."""
    if embedder is None:
        from .embed import get_embedder

        embedder = get_embedder(conn)
    now = int(time.time())
    model_id = str(embedder.model_id)
    counts = {"facts": 0, "summaries": 0}
    for table, owner_type, key in (("facts", "fact", "facts"), ("summaries", "summary", "summaries")):
        rows = conn.execute(f"SELECT id, text FROM {table} ORDER BY id").fetchall()
        for start in range(0, len(rows), max(1, int(batch_size))):
            chunk = rows[start : start + max(1, int(batch_size))]
            texts = [str(r["text"] or "") for r in chunk]
            vecs = embedder.encode(texts)
            for row, vec in zip(chunk, vecs):
                store_embedding(conn, owner_type, int(row["id"]), model_id, vec, now)
                counts[key] += 1
    rebuilt = rebuild(conn, model_id=model_id)
    return {"model": model_id, **counts, "indexed": rebuilt}


def rebuild(conn: sqlite3.Connection, model_id: str | None = None) -> dict[str, Any]:
    """Rebuild the vector index from the embeddings table (source of truth)."""
    if model_id is None:
        model_id = active_model(conn) or "minishlab/blink-multilingual-64M-int8"
    model_id = str(model_id)
    if get_backend(conn) == "usearch":
        conn.execute("DELETE FROM vector_indexes")
        Index = _usearch()
        n_facts = 0
        n_summaries = 0
        for kind, owner_type, table in (("facts", "fact", "facts"), ("summaries", "summary", "summaries")):
            banks = [r[0] for r in conn.execute(f"SELECT DISTINCT bank_id FROM {table}")]
            for bank_id in banks:
                rows = conn.execute(
                    f"SELECT e.owner_id, e.vector, e.dim FROM embeddings e JOIN {table} t ON t.id = e.owner_id "
                    "WHERE e.owner_type=? AND e.model=? AND t.bank_id=?",
                    (owner_type, model_id, bank_id),
                ).fetchall()
                if not rows:
                    continue
                dim = int(rows[0]["dim"])
                idx = Index(ndim=dim, metric="cos", dtype="f32")
                keys = np.array([int(r["owner_id"]) for r in rows], dtype=np.uint64)
                vecs = np.stack([unpack_vec(r["vector"]) for r in rows]).astype(np.float32)
                idx.add(keys, vecs)
                _usearch_save(conn, f"{kind}:{bank_id}", model_id, dim, idx, int(__import__("time").time()))
                if kind == "facts":
                    n_facts += len(rows)
                else:
                    n_summaries += len(rows)
        _finish_rebuild_setting(conn, model_id, n_facts + n_summaries)
        return {"facts": n_facts, "summaries": n_summaries, "model": model_id}
    conn.execute("DELETE FROM vec_facts_fast")
    conn.execute("DELETE FROM vec_summaries_fast")
    n_facts = 0
    n_summaries = 0
    for row in conn.execute(
        "SELECT e.owner_id, e.vector, f.bank_id FROM embeddings e JOIN facts f ON f.id = e.owner_id "
        "WHERE e.owner_type='fact' AND e.model=?",
        (model_id,),
    ):
        conn.execute(
            "INSERT INTO vec_facts_fast(fact_id, embedding, bank_id) VALUES (?,?,?)",
            (int(row[0]), row[1], row[2]),
        )
        n_facts += 1
    for row in conn.execute(
        "SELECT e.owner_id, e.vector, s.bank_id FROM embeddings e JOIN summaries s ON s.id = e.owner_id "
        "WHERE e.owner_type='summary' AND e.model=?",
        (model_id,),
    ):
        conn.execute(
            "INSERT INTO vec_summaries_fast(summary_id, embedding, bank_id) VALUES (?,?,?)",
            (int(row[0]), row[1], row[2]),
        )
        n_summaries += 1
    _finish_rebuild_setting(conn, model_id, n_facts + n_summaries)
    return {"facts": n_facts, "summaries": n_summaries, "model": model_id}


def _finish_rebuild_setting(conn: sqlite3.Connection, model_id: str, indexed: int) -> None:
    from . import config

    if indexed > 0:
        config.set_setting(conn, "vector.index_model", model_id)
        return
    facts_total = int(conn.execute("SELECT count(*) FROM facts").fetchone()[0])
    summaries_total = int(conn.execute("SELECT count(*) FROM summaries").fetchone()[0])
    emb_total = int(conn.execute("SELECT count(*) FROM embeddings").fetchone()[0])
    if facts_total + summaries_total == 0 and emb_total == 0:
        conn.execute("DELETE FROM settings WHERE key='vector.index_model'")
