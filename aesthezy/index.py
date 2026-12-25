"""Vector index: sqlite-vec vec0 (default) or USearch (optional extra `[usearch]`).
`embeddings` is the source of truth; either backend is rebuildable from it."""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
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
    row = conn.execute("SELECT dim FROM vector_indexes WHERE name=?", (name,)).fetchone()
    if row is None:
        return
    idx = _usearch_load(conn, name, int(row["dim"]))
    try:
        idx.remove(np.array([oid], dtype=np.uint64))
    except Exception:
        return
    _usearch_save(conn, name, "unknown", int(row["dim"]), idx, int(__import__("time").time()))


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

def upsert_fact(conn: sqlite3.Connection, fact_id: int, bank_id: str, vec: Any) -> None:
    if get_backend(conn) == "usearch":
        _usearch_upsert(conn, "facts", fact_id, bank_id, vec)
        return
    _vec_upsert(conn, "vec_facts_fast", "fact_id", fact_id, bank_id, vec)


def upsert_summary(conn: sqlite3.Connection, summary_id: int, bank_id: str, vec: Any) -> None:
    if get_backend(conn) == "usearch":
        _usearch_upsert(conn, "summaries", summary_id, bank_id, vec)
        return
    _vec_upsert(conn, "vec_summaries_fast", "summary_id", summary_id, bank_id, vec)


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


def rebuild(conn: sqlite3.Connection, model_id: str | None = None) -> dict[str, int]:
    """Rebuild the vector index from the embeddings table (source of truth)."""
    if model_id is None:
        row = conn.execute(
            "SELECT model FROM embeddings WHERE owner_type='fact' ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        model_id = row[0] if row else "minishlab/blink-multilingual-64M-int8"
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
        return {"facts": n_facts, "summaries": n_summaries}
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
    return {"facts": n_facts, "summaries": n_summaries}
