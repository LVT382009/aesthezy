"""Undo the last retain operation using a compact journal (schema v3)."""
from __future__ import annotations

import json
import sqlite3
from typing import Any

from . import db, index, trust
from .embed import get_embedder

_FACT_FIELDS = (
    "status",
    "valid_to",
    "invalidated_at",
    "superseded_by",
    "pinned",
    "text",
    "content_hash",
    "mentioned_at",
    "confidence",
    "source_ids",
    "trust",
    "model",
)
_SUMMARY_FIELDS = ("status", "superseded_by", "valid_to", "text")


def snapshot_bank(conn: sqlite3.Connection, bank_id: str) -> dict[str, Any]:
    facts = {int(r["id"]): dict(r) for r in conn.execute("SELECT * FROM facts WHERE bank_id=?", (bank_id,))}
    summaries = {
        int(r["id"]): dict(r) for r in conn.execute("SELECT * FROM summaries WHERE bank_id=?", (bank_id,))
    }
    sources = {int(r["id"]) for r in conn.execute("SELECT id FROM sources WHERE bank_id=?", (bank_id,))}
    entities = {int(r["id"]) for r in conn.execute("SELECT id FROM entities WHERE bank_id=?", (bank_id,))}
    links = {
        (int(r["fact_id"]), int(r["entity_id"]))
        for r in conn.execute(
            "SELECT fe.fact_id, fe.entity_id FROM fact_entities fe "
            "JOIN facts f ON f.id = fe.fact_id WHERE f.bank_id=?",
            (bank_id,),
        )
    }
    return {
        "facts": facts,
        "summaries": summaries,
        "sources": sources,
        "entities": entities,
        "links": links,
    }


def record_retain_op(
    conn: sqlite3.Connection,
    bank_id: str,
    before: dict[str, Any],
    now: int,
) -> int | None:
    """Diff the bank after a retain call and journal enough state to undo it."""
    after = snapshot_bank(conn, bank_id)
    before_facts = before["facts"]
    after_facts = after["facts"]
    before_summaries = before["summaries"]
    after_summaries = after["summaries"]

    created_facts = sorted(set(after_facts) - set(before_facts))
    created_summaries = sorted(set(after_summaries) - set(before_summaries))

    changed_facts: list[dict[str, Any]] = []
    for fid in sorted(set(before_facts) & set(after_facts)):
        old = before_facts[fid]
        new = after_facts[fid]
        if not any(old.get(field) != new.get(field) for field in _FACT_FIELDS):
            continue
        entry: dict[str, Any] = {"id": fid}
        for field in _FACT_FIELDS:
            if field != "text":
                entry[field] = old.get(field)
        if old.get("text") != new.get("text"):
            entry["_old_text"] = old.get("text") or ""
            entry["_old_content_hash"] = old.get("content_hash") or ""
        changed_facts.append(entry)

    changed_summaries: list[dict[str, Any]] = []
    for sid in sorted(set(before_summaries) & set(after_summaries)):
        old = before_summaries[sid]
        new = after_summaries[sid]
        if not any(old.get(field) != new.get(field) for field in _SUMMARY_FIELDS):
            continue
        entry = {"id": sid}
        for field in _SUMMARY_FIELDS:
            if field != "text":
                entry[field] = old.get(field)
        changed_summaries.append(entry)

    new_sources = sorted(after["sources"] - before["sources"])
    new_entities = sorted(after["entities"] - before["entities"])
    new_links = sorted(after["links"] - before["links"])
    if not (created_facts or created_summaries or changed_facts or changed_summaries or new_sources or new_entities):
        return None

    cur = conn.execute(
        "INSERT INTO retain_ops(bank_id, ts, undone, detail) VALUES (?, ?, 0, '{}')",
        (bank_id, now),
    )
    op_id = int(cur.lastrowid)
    for entry in changed_facts:
        old_text = entry.pop("_old_text", None)
        old_hash = entry.pop("_old_content_hash", None)
        if old_text is not None:
            rev = conn.execute(
                "INSERT INTO fact_revisions(fact_id, op_id, text, content_hash, mentioned_at, confidence, "
                "source_ids, trust, model, replaced_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    entry["id"],
                    op_id,
                    old_text,
                    old_hash or "",
                    entry.get("mentioned_at"),
                    entry.get("confidence"),
                    entry.get("source_ids") or "[]",
                    entry.get("trust"),
                    entry.get("model"),
                    now,
                ),
            )
            entry["revision_id"] = int(rev.lastrowid)
    detail = {
        "created_facts": created_facts,
        "created_summaries": created_summaries,
        "changed_facts": changed_facts,
        "changed_summaries": changed_summaries,
        "new_sources": new_sources,
        "new_entities": new_entities,
        "new_links": [list(x) for x in new_links],
    }
    conn.execute(
        "UPDATE retain_ops SET detail=? WHERE id=?",
        (json.dumps(detail, ensure_ascii=False, default=str), op_id),
    )
    return op_id


def _delete_fact(conn: sqlite3.Connection, fact_id: int) -> None:
    index.delete_fact(conn, fact_id)
    conn.execute("DELETE FROM embeddings WHERE owner_type='fact' AND owner_id=?", (fact_id,))
    conn.execute("DELETE FROM edges WHERE src_fact_id=? OR dst_fact_id=?", (fact_id, fact_id))
    conn.execute("DELETE FROM fact_entities WHERE fact_id=?", (fact_id,))
    conn.execute("DELETE FROM facts WHERE id=?", (fact_id,))


def _delete_summary(conn: sqlite3.Connection, summary_id: int) -> None:
    index.delete_summary(conn, summary_id)
    conn.execute("DELETE FROM embeddings WHERE owner_type='summary' AND owner_id=?", (summary_id,))
    conn.execute("DELETE FROM summaries WHERE id=?", (summary_id,))


def _recompute_entity_summary(conn: sqlite3.Connection, entity_id: int) -> None:
    rows = conn.execute(
        "SELECT f.text FROM fact_entities fe JOIN facts f ON f.id = fe.fact_id "
        "WHERE fe.entity_id=? AND f.status='active' ORDER BY f.id DESC LIMIT 3",
        (entity_id,),
    ).fetchall()
    summary = " | ".join(r["text"] for r in rows)[:400] if rows else None
    conn.execute("UPDATE entities SET summary=? WHERE id=?", (summary, entity_id))


def undo_last(
    conn: sqlite3.Connection,
    bank_id: str = "default",
    *,
    embedder: Any = None,
) -> dict[str, Any]:
    row = conn.execute(
        "SELECT id, ts, detail FROM retain_ops WHERE bank_id=? AND undone=0 ORDER BY id DESC LIMIT 1",
        (bank_id,),
    ).fetchone()
    if row is None:
        raise ValueError("nothing to undo")
    op_id = int(row["id"])
    try:
        detail = json.loads(row["detail"] or "{}")
    except ValueError:
        detail = {}
    created_facts = [int(x) for x in detail.get("created_facts", [])]
    created_summaries = [int(x) for x in detail.get("created_summaries", [])]
    changed_facts = detail.get("changed_facts", [])
    changed_summaries = detail.get("changed_summaries", [])
    new_sources = [int(x) for x in detail.get("new_sources", [])]
    new_entities = [int(x) for x in detail.get("new_entities", [])]
    new_links = [(int(x[0]), int(x[1])) for x in detail.get("new_links", [])]
    now = db.now_ts()
    restored_facts = 0
    restored_summaries = 0

    with conn:
        if created_facts:
            placeholders = ",".join("?" for _ in created_facts)
            conn.execute(
                f"UPDATE facts SET superseded_by=NULL WHERE superseded_by IN ({placeholders})",
                tuple(created_facts),
            )
        if created_summaries:
            placeholders = ",".join("?" for _ in created_summaries)
            conn.execute(
                f"UPDATE summaries SET superseded_by=NULL WHERE superseded_by IN ({placeholders})",
                tuple(created_summaries),
            )

        for entry in changed_facts:
            fid = int(entry["id"])
            if conn.execute("SELECT 1 FROM facts WHERE id=?", (fid,)).fetchone() is None:
                continue
            rev = None
            if entry.get("revision_id"):
                rev = conn.execute(
                    "SELECT * FROM fact_revisions WHERE id=?", (int(entry["revision_id"]),)
                ).fetchone()
            if rev is not None:
                text = str(rev["text"])
                conn.execute(
                    "UPDATE facts SET text=?, content_hash=?, mentioned_at=?, confidence=?, source_ids=?, "
                    "trust=?, model=?, status=?, valid_to=?, invalidated_at=?, superseded_by=?, pinned=?, "
                    "updated_at=? WHERE id=?",
                    (
                        text,
                        rev["content_hash"],
                        rev["mentioned_at"],
                        rev["confidence"],
                        rev["source_ids"],
                        rev["trust"],
                        rev["model"],
                        entry.get("status"),
                        entry.get("valid_to"),
                        entry.get("invalidated_at"),
                        entry.get("superseded_by"),
                        entry.get("pinned", 0),
                        now,
                        fid,
                    ),
                )
                if embedder is None:
                    embedder = get_embedder(conn)
                vec = embedder.encode([text])[0]
                index.store_embedding(conn, "fact", fid, embedder.model_id, vec, now)
                index.upsert_fact(conn, fid, bank_id, vec)
            else:
                conn.execute(
                    "UPDATE facts SET status=?, valid_to=?, invalidated_at=?, superseded_by=?, pinned=?, "
                    "mentioned_at=?, confidence=?, source_ids=?, trust=?, model=?, updated_at=? WHERE id=?",
                    (
                        entry.get("status"),
                        entry.get("valid_to"),
                        entry.get("invalidated_at"),
                        entry.get("superseded_by"),
                        entry.get("pinned", 0),
                        entry.get("mentioned_at"),
                        entry.get("confidence"),
                        entry.get("source_ids"),
                        entry.get("trust"),
                        entry.get("model"),
                        now,
                        fid,
                    ),
                )
            restored_facts += 1

        for entry in changed_summaries:
            sid = int(entry["id"])
            if conn.execute("SELECT 1 FROM summaries WHERE id=?", (sid,)).fetchone() is None:
                continue
            conn.execute(
                "UPDATE summaries SET status=?, superseded_by=?, valid_to=?, updated_at=? WHERE id=?",
                (entry.get("status"), entry.get("superseded_by"), entry.get("valid_to"), now, sid),
            )
            restored_summaries += 1

        for fid, eid in new_links:
            conn.execute("DELETE FROM fact_entities WHERE fact_id=? AND entity_id=?", (fid, eid))
        for fid in created_facts:
            _delete_fact(conn, fid)
        for sid in created_summaries:
            _delete_summary(conn, sid)

        referenced: set[int] = set()
        for r in conn.execute("SELECT source_ids FROM facts"):
            referenced.update(trust.parse_source_ids(r["source_ids"]))
        for r in conn.execute("SELECT source_ids FROM summaries"):
            referenced.update(trust.parse_source_ids(r["source_ids"]))
        deleted_sources = 0
        for sid in new_sources:
            if sid not in referenced:
                conn.execute("DELETE FROM sources WHERE id=?", (sid,))
                deleted_sources += 1

        deleted_entities = 0
        for eid in new_entities:
            if conn.execute("SELECT 1 FROM fact_entities WHERE entity_id=? LIMIT 1", (eid,)).fetchone() is None:
                conn.execute("DELETE FROM entities WHERE id=?", (eid,))
                deleted_entities += 1
        for r in conn.execute("SELECT id FROM entities WHERE bank_id=?", (bank_id,)):
            _recompute_entity_summary(conn, int(r["id"]))

        conn.execute("DELETE FROM fact_revisions WHERE op_id=?", (op_id,))
        conn.execute("UPDATE retain_ops SET undone=1 WHERE id=?", (op_id,))
        result = {
            "op_id": op_id,
            "deleted_facts": len(created_facts),
            "deleted_summaries": len(created_summaries),
            "restored_facts": restored_facts,
            "restored_summaries": restored_summaries,
            "deleted_sources": deleted_sources,
            "deleted_entities": deleted_entities,
        }
        db.audit(conn, "undo", actor="user", target_type="retain_op", target_id=op_id, detail=result)
    return result
