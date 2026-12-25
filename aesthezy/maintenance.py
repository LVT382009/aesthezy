"""Maintenance: prune old audit/cache/tombstones and optionally compact the DB."""
from __future__ import annotations

import sqlite3
from typing import Any

from . import db


def cleanup(
    conn: sqlite3.Connection,
    *,
    audit_days: int = 90,
    cache_days: int = 30,
    tombstone_days: int = 90,
    vacuum: bool = False,
) -> dict[str, Any]:
    if audit_days < 0 or cache_days < 0 or tombstone_days < 0:
        raise ValueError("cleanup day thresholds must be non-negative")
    now = db.now_ts()
    audit_cutoff = now - audit_days * 86400
    cache_cutoff = now - cache_days * 86400
    tombstone_cutoff = now - tombstone_days * 86400
    with conn:
        audit_deleted = conn.execute("DELETE FROM audit_log WHERE ts < ?", (audit_cutoff,)).rowcount
        cache_deleted = conn.execute("DELETE FROM llm_cache WHERE created_at < ?", (cache_cutoff,)).rowcount
        tombstone_deleted = conn.execute(
            "DELETE FROM tombstones WHERE forgotten_at < ?", (tombstone_cutoff,)
        ).rowcount
        db.audit(
            conn,
            "cleanup",
            actor="user",
            detail={
                "audit_deleted": audit_deleted,
                "cache_deleted": cache_deleted,
                "tombstone_deleted": tombstone_deleted,
                "vacuum": bool(vacuum),
            },
        )
    if vacuum:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("VACUUM")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return {
        "audit_deleted": int(audit_deleted),
        "cache_deleted": int(cache_deleted),
        "tombstone_deleted": int(tombstone_deleted),
        "vacuum": bool(vacuum),
    }
