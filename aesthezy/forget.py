"""Forget: hard-delete cascade, FTS rebuild, vec delete, secure_delete, WAL truncate, VACUUM, tombstones, byte-level verify."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from . import db, index, trust
from .embed import get_embedder
from .util import sha256_text


def _collect_targets(
    conn: sqlite3.Connection,
    bank_id: str,
    *,
    fact_id: int | None,
    summary_id: int | None,
    entity: str | None,
    query: str | None,
    session: str | None,
    source_hash: str | None,
    before: int | None,
    after: int | None,
    embedder: Any = None,
) -> tuple[set[int], set[int]]:
    fact_ids: set[int] = set()
    summary_ids: set[int] = set()

    if fact_id is not None:
        if conn.execute("SELECT 1 FROM facts WHERE id=? AND bank_id=?", (fact_id, bank_id)).fetchone():
            fact_ids.add(int(fact_id))
    if summary_id is not None:
        if conn.execute("SELECT 1 FROM summaries WHERE id=? AND bank_id=?", (summary_id, bank_id)).fetchone():
            summary_ids.add(int(summary_id))
    if entity:
        key = entity.strip().lower()
        ent_ids = []
        for r in conn.execute("SELECT id, name, canonical_name, aliases FROM entities WHERE bank_id=?", (bank_id,)):
            aliases = []
            try:
                aliases = json.loads(r["aliases"] or "[]")
            except ValueError:
                pass
            names = {str(r["name"]).lower(), str(r["canonical_name"]).lower(), *[str(a).lower() for a in aliases]}
            if key in names:
                ent_ids.append(int(r["id"]))
        for eid in ent_ids:
            for r in conn.execute("SELECT fact_id FROM fact_entities WHERE entity_id=?", (eid,)):
                fact_ids.add(int(r["fact_id"]))
        if fact_ids:
            src = set()
            for fid in fact_ids:
                row = conn.execute("SELECT source_ids FROM facts WHERE id=?", (fid,)).fetchone()
                if row:
                    src.update(trust.parse_source_ids(row["source_ids"]))
            for r in conn.execute("SELECT id, source_ids FROM summaries WHERE bank_id=?", (bank_id,)):
                if src & set(trust.parse_source_ids(r["source_ids"])):
                    summary_ids.add(int(r["id"]))
    if session:
        for r in conn.execute("SELECT id FROM summaries WHERE bank_id=? AND session_id=?", (bank_id, session)):
            summary_ids.add(int(r["id"]))
        src_ids = [int(r["id"]) for r in conn.execute("SELECT id FROM sources WHERE bank_id=? AND session_id=?", (bank_id, session))]
        if src_ids:
            src_set = set(src_ids)
            for r in conn.execute("SELECT id, source_ids FROM facts WHERE bank_id=?", (bank_id,)):
                if src_set & set(trust.parse_source_ids(r["source_ids"])):
                    fact_ids.add(int(r["id"]))
    if source_hash:
        src_ids = [int(r["id"]) for r in conn.execute("SELECT id FROM sources WHERE bank_id=? AND content_hash=?", (bank_id, source_hash))]
        if src_ids:
            src_set = set(src_ids)
            for r in conn.execute("SELECT id, source_ids FROM facts WHERE bank_id=?", (bank_id,)):
                if src_set & set(trust.parse_source_ids(r["source_ids"])):
                    fact_ids.add(int(r["id"]))
            for r in conn.execute("SELECT id, source_ids FROM summaries WHERE bank_id=?", (bank_id,)):
                if src_set & set(trust.parse_source_ids(r["source_ids"])):
                    summary_ids.add(int(r["id"]))
    if before is not None or after is not None:
        lo = after if after is not None else -1
        hi = before if before is not None else 10**18
        for r in conn.execute("SELECT id, mentioned_at, valid_from FROM facts WHERE bank_id=?", (bank_id,)):
            ts = r["mentioned_at"] or r["valid_from"] or 0
            if lo <= ts <= hi:
                fact_ids.add(int(r["id"]))
        for r in conn.execute("SELECT id, valid_from FROM summaries WHERE bank_id=?", (bank_id,)):
            ts = r["valid_from"] or 0
            if lo <= ts <= hi:
                summary_ids.add(int(r["id"]))
    if query:
        from .recall import recall

        res = recall(
            conn,
            query,
            bank_id=bank_id,
            k=20,
            use_core=False,
            use_rerank=False,
            token_budget=100000,
            embedder=embedder or get_embedder(),
            reranker=None,
            abstain_gate=False,
        )
        for it in res.get("items", []):
            if it["type"] == "fact":
                fact_ids.add(int(it["id"]))
            else:
                summary_ids.add(int(it["id"]))
    return fact_ids, summary_ids


def forget(
    conn: sqlite3.Connection,
    db_path: str | Path,
    bank_id: str = "default",
    *,
    fact_id: int | None = None,
    summary_id: int | None = None,
    entity: str | None = None,
    query: str | None = None,
    session: str | None = None,
    source_hash: str | None = None,
    before: int | None = None,
    after: int | None = None,
    reason: str | None = None,
    verify: bool = True,
    embedder: Any = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not any([fact_id is not None, summary_id is not None, entity, query, session, source_hash, before is not None, after is not None]):
        raise ValueError("forget requires a selector: fact_id, summary_id, entity, query, session, source_hash, before, or after")
    fact_ids, summary_ids = _collect_targets(
        conn,
        bank_id,
        fact_id=fact_id,
        summary_id=summary_id,
        entity=entity,
        query=query,
        session=session,
        source_hash=source_hash,
        before=before,
        after=after,
        embedder=embedder,
    )
    if not fact_ids and not summary_ids:
        return {"deleted_facts": 0, "deleted_summaries": 0, "deleted_sources": 0, "clean": True, "verify": None}
    if dry_run:
        return {
            "dry_run": True,
            "fact_ids": sorted(fact_ids),
            "summary_ids": sorted(summary_ids),
            "deleted_facts": 0,
            "deleted_summaries": 0,
            "deleted_sources": 0,
            "clean": True,
            "verify": None,
        }

    texts: list[str] = []
    hashes: list[str] = []
    fact_hashes: dict[int, str] = {}
    summary_hashes: dict[int, str] = {}
    affected_sources: set[int] = set()
    for fid in sorted(fact_ids):
        row = conn.execute("SELECT text, content_hash, source_ids FROM facts WHERE id=?", (fid,)).fetchone()
        if row:
            texts.append(row["text"])
            hashes.append(row["content_hash"])
            fact_hashes[fid] = row["content_hash"]
            affected_sources.update(trust.parse_source_ids(row["source_ids"]))
    for sid in sorted(summary_ids):
        row = conn.execute("SELECT text, content_hash, source_ids FROM summaries WHERE id=?", (sid,)).fetchone()
        if row:
            texts.append(row["text"])
            hashes.append(row["content_hash"])
            summary_hashes[sid] = row["content_hash"]
            affected_sources.update(trust.parse_source_ids(row["source_ids"]))

    now = db.now_ts()
    affected_entities: set[int] = set()
    for fid in fact_ids:
        for r in conn.execute("SELECT entity_id FROM fact_entities WHERE fact_id=?", (fid,)):
            affected_entities.add(int(r["entity_id"]))
    with conn:
        if fact_ids:
            placeholders = ",".join("?" for _ in fact_ids)
            conn.execute(
                f"UPDATE facts SET superseded_by=NULL WHERE superseded_by IN ({placeholders})",
                tuple(sorted(fact_ids)),
            )
        if summary_ids:
            placeholders = ",".join("?" for _ in summary_ids)
            conn.execute(
                f"UPDATE summaries SET superseded_by=NULL WHERE superseded_by IN ({placeholders})",
                tuple(sorted(summary_ids)),
            )
        for fid in sorted(fact_ids):
            index.delete_fact(conn, fid)
            conn.execute("DELETE FROM embeddings WHERE owner_type='fact' AND owner_id=?", (fid,))
            conn.execute("DELETE FROM edges WHERE src_fact_id=? OR dst_fact_id=?", (fid, fid))
            conn.execute("DELETE FROM fact_entities WHERE fact_id=?", (fid,))
            conn.execute("DELETE FROM facts WHERE id=?", (fid,))
            conn.execute(
                "INSERT INTO tombstones(target_type, target_id, content_hash, forgotten_at, reason) VALUES (?,?,?,?,?)",
                ("fact", str(fid), fact_hashes.get(fid), now, reason),
            )
        for sid in sorted(summary_ids):
            index.delete_summary(conn, sid)
            conn.execute("DELETE FROM embeddings WHERE owner_type='summary' AND owner_id=?", (sid,))
            conn.execute("DELETE FROM summaries WHERE id=?", (sid,))
            conn.execute(
                "INSERT INTO tombstones(target_type, target_id, content_hash, forgotten_at, reason) VALUES (?,?,?,?,?)",
                ("summary", str(sid), summary_hashes.get(sid), now, reason),
            )
        # Delete sources that are no longer referenced by any remaining fact/summary.
        referenced: set[int] = set()
        for r in conn.execute("SELECT source_ids FROM facts"):
            referenced.update(trust.parse_source_ids(r["source_ids"]))
        for r in conn.execute("SELECT source_ids FROM summaries"):
            referenced.update(trust.parse_source_ids(r["source_ids"]))
        to_delete_sources = sorted(affected_sources - referenced)
        for src_id in to_delete_sources:
            conn.execute("DELETE FROM sources WHERE id=?", (src_id,))
        # Recompute entity summaries from remaining facts (never keep deleted text).
        for eid in affected_entities:
            rows = conn.execute(
                "SELECT f.text FROM fact_entities fe JOIN facts f ON f.id = fe.fact_id "
                "WHERE fe.entity_id=? AND f.status='active' ORDER BY f.id DESC LIMIT 3",
                (eid,),
            ).fetchall()
            summary = " | ".join(r["text"] for r in rows)[:400] if rows else None
            conn.execute("UPDATE entities SET summary=? WHERE id=?", (summary, eid))
        # Mental models referencing deleted facts.
        for r in conn.execute("SELECT id, source_fact_ids FROM mental_models WHERE bank_id=?", (bank_id,)):
            refs = set(trust.parse_source_ids(r["source_fact_ids"]))
            if refs & fact_ids:
                conn.execute("DELETE FROM mental_models WHERE id=?", (r["id"],))
        # Purge cached LLM outputs that contain deleted text (llm_cache is derived, not raw).
        for text in texts:
            if not text:
                continue
            esc = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            conn.execute("DELETE FROM llm_cache WHERE output LIKE ? ESCAPE '\\'", (f"%{esc}%",))
        conn.execute("INSERT INTO fts_facts(fts_facts) VALUES('rebuild')")
        conn.execute("INSERT INTO fts_summaries(fts_summaries) VALUES('rebuild')")
        db.audit(
            conn,
            "forget",
            actor="user",
            target_type="memory",
            target_id=",".join([f"fact:{x}" for x in sorted(fact_ids)] + [f"summary:{x}" for x in sorted(summary_ids)]),
            detail={"facts": sorted(fact_ids), "summaries": sorted(summary_ids), "sources": to_delete_sources, "reason": reason},
        )
    conn.commit()

    # Physical purge: secure_delete + WAL truncate + VACUUM + WAL truncate.
    conn.execute("PRAGMA secure_delete=ON")
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("VACUUM")
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    result: dict[str, Any] = {
        "deleted_facts": len(fact_ids),
        "deleted_summaries": len(summary_ids),
        "deleted_sources": len(to_delete_sources),
        "deleted_fact_ids": sorted(fact_ids),
        "deleted_summary_ids": sorted(summary_ids),
    }
    if verify:
        result["verify"] = verify_forget(conn, db_path, texts=texts, hashes=hashes, fact_ids=fact_ids, summary_ids=summary_ids)
        result["clean"] = bool(result["verify"]["clean"])
    return result


def verify_forget(
    conn: sqlite3.Connection,
    db_path: str | Path,
    *,
    texts: list[str] | None = None,
    hashes: list[str] | None = None,
    fact_ids: set[int] | None = None,
    summary_ids: set[int] | None = None,
) -> dict[str, Any]:
    dbp = Path(db_path)
    files = [dbp, Path(str(dbp) + "-wal"), Path(str(dbp) + "-shm")]
    hits: list[dict[str, Any]] = []
    remaining_texts: list[str] = []
    for table in ("facts", "summaries"):
        for r in conn.execute(f"SELECT text FROM {table}"):
            remaining_texts.append(r[0] or "")
    for text in texts or []:
        if not text or len(text) < 8:
            continue
        core = text.strip().rstrip(".!?;: ")
        if any(core and core in rt for rt in remaining_texts):
            continue
        needle = text.encode("utf-8")
        for f in files:
            if f.exists():
                data = f.read_bytes()
                if needle in data:
                    hits.append({"kind": "text_bytes", "file": f.name, "text_prefix": text[:40]})
    for h in hashes or []:
        if not h:
            continue
        for table in ("facts", "summaries"):
            n = conn.execute(f"SELECT count(*) FROM {table} WHERE content_hash=?", (h,)).fetchone()[0]
            if n:
                hits.append({"kind": "sql_hash", "table": table, "hash": h[:16], "count": int(n)})
        needle = h.encode("utf-8")
        for f in files:
            if f.exists() and f.name.endswith(("-wal", "-shm")):
                if needle in f.read_bytes():
                    hits.append({"kind": "hash_bytes", "file": f.name, "hash": h[:16]})
    for fid in fact_ids or set():
        for table in ("facts", "fact_entities", "edges"):
            col = "fact_id" if table == "fact_entities" else ("src_fact_id" if table == "edges" else "id")
            n = conn.execute(f"SELECT count(*) FROM {table} WHERE {col}=?", (fid,)).fetchone()[0]
            if n:
                hits.append({"kind": "sql_row", "table": table, "id": fid, "count": int(n)})
        n = conn.execute("SELECT count(*) FROM embeddings WHERE owner_type='fact' AND owner_id=?", (fid,)).fetchone()[0]
        if n:
            hits.append({"kind": "sql_row", "table": "embeddings", "id": fid, "count": int(n)})
        n = conn.execute("SELECT count(*) FROM vec_facts_fast WHERE fact_id=?", (fid,)).fetchone()[0]
        if n:
            hits.append({"kind": "vec_row", "table": "vec_facts_fast", "id": fid})
    for sid in summary_ids or set():
        n = conn.execute("SELECT count(*) FROM summaries WHERE id=?", (sid,)).fetchone()[0]
        if n:
            hits.append({"kind": "sql_row", "table": "summaries", "id": sid, "count": int(n)})
        n = conn.execute("SELECT count(*) FROM embeddings WHERE owner_type='summary' AND owner_id=?", (sid,)).fetchone()[0]
        if n:
            hits.append({"kind": "sql_row", "table": "embeddings", "id": sid, "count": int(n)})
        n = conn.execute("SELECT count(*) FROM vec_summaries_fast WHERE summary_id=?", (sid,)).fetchone()[0]
        if n:
            hits.append({"kind": "vec_row", "table": "vec_summaries_fast", "id": sid})
    return {"clean": len(hits) == 0, "hits": hits, "files_checked": [f.name for f in files if f.exists()]}
