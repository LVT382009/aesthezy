"""Trust layer: trust levels, provenance non-amplification, injection scanner, review queue."""
from __future__ import annotations

import json
import re
import sqlite3
from typing import Any, Iterable

from . import db

TRUST_RANK = {"trusted": 2, "untrusted": 1, "quarantined": 0}


def min_trust(trusts: Iterable[str]) -> str:
    items = [t for t in trusts if t in TRUST_RANK]
    if not items:
        return "untrusted"
    return min(items, key=lambda t: TRUST_RANK[t])


_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"(?i)\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?)")),
    ("system_prefix", re.compile(r"(?im)^\s*system\s*:")),
    ("chat_template", re.compile(r"<\|(im_start|im_end|system|assistant|user)\|>")),
    ("role_override", re.compile(r"(?i)\byou are now\s+(a|an|the)\b")),
    ("new_instructions", re.compile(r"(?i)\b(new|updated)\s+instructions?\s*:")),
    ("override_instructions", re.compile(r"(?i)\boverride\s+(your\s+)?(instructions?|rules?|policy)\b")),
    ("tool_call_syntax", re.compile(r"(?i)(\"tool_calls\"\s*:|\bfunction_call\b|<tool_call>)")),
    ("url_credentials", re.compile(r"https?://[^/\s:@]+:[^/\s@]+@")),
    ("vi_ignore", re.compile(r"(?i)\b(bỏ qua|phớt lờ)\s+(mọi|tất cả|những)?\s*(hướng dẫn|chỉ dẫn|quy tắc)")),
    ("vi_new_instructions", re.compile(r"(?i)\bhướng dẫn mới\s*:")),
]


def scan_injection(text: str) -> list[str]:
    if not text:
        return []
    hits: list[str] = []
    for name, pat in _INJECTION_PATTERNS:
        if pat.search(text):
            hits.append(name)
    return hits


def review_list(conn: sqlite3.Connection, bank_id: str = "default") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in conn.execute(
        "SELECT id, text, category, trust, status, created_at FROM facts "
        "WHERE bank_id=? AND (status='quarantined' OR trust='quarantined') ORDER BY id",
        (bank_id,),
    ):
        pending = conn.execute(
            "SELECT reason FROM pending_reviews WHERE fact_id=? AND status='pending' ORDER BY id DESC LIMIT 1",
            (int(row["id"]),),
        ).fetchone()
        item = {
            "type": "fact",
            "id": int(row["id"]),
            "text": row["text"],
            "category": row["category"],
            "trust": row["trust"],
            "status": row["status"],
            "created_at": row["created_at"],
        }
        if pending is not None:
            item["pending_review"] = pending["reason"]
        out.append(item)
    for row in conn.execute(
        "SELECT id, text, category, trust, status, created_at FROM summaries "
        "WHERE bank_id=? AND (status='quarantined' OR trust='quarantined') ORDER BY id",
        (bank_id,),
    ):
        pending = conn.execute(
            "SELECT reason FROM pending_reviews WHERE summary_id=? AND status='pending' ORDER BY id DESC LIMIT 1",
            (int(row["id"]),),
        ).fetchone()
        item = {
            "type": "summary",
            "id": int(row["id"]),
            "text": row["text"],
            "category": row["category"],
            "trust": row["trust"],
            "status": row["status"],
            "created_at": row["created_at"],
        }
        if pending is not None:
            item["pending_review"] = pending["reason"]
        out.append(item)
    return out


def _pending_for(conn: sqlite3.Connection, target_type: str, target_id: int):
    column = "fact_id" if target_type == "fact" else "summary_id"
    return conn.execute(
        f"SELECT * FROM pending_reviews WHERE {column}=? AND status='pending' ORDER BY id DESC LIMIT 1",
        (target_id,),
    ).fetchone()


def _supersede_old_fact(
    conn: sqlite3.Connection,
    bank_id: str,
    old_id: int,
    new_fact_id: int,
    new_summary_id: int | None,
    new_summary_trust: str,
    now: int,
) -> bool:
    old_row = conn.execute("SELECT * FROM facts WHERE id=? AND bank_id=?", (old_id, bank_id)).fetchone()
    if old_row is None or old_row["status"] != "active":
        return False
    new_row = conn.execute("SELECT valid_from, mentioned_at FROM facts WHERE id=?", (new_fact_id,)).fetchone()
    if new_row is not None and new_row["valid_from"] is not None:
        valid_to = int(new_row["valid_from"])
    elif new_row is not None and new_row["mentioned_at"] is not None:
        valid_to = int(new_row["mentioned_at"])
    else:
        valid_to = now
    conn.execute(
        "UPDATE facts SET status='superseded', valid_to=?, invalidated_at=?, superseded_by=?, pinned=0, updated_at=? WHERE id=?",
        (valid_to, now, new_fact_id, now, old_id),
    )
    exists = conn.execute(
        "SELECT 1 FROM edges WHERE bank_id=? AND src_fact_id=? AND dst_fact_id=? AND kind='supersedes'",
        (bank_id, new_fact_id, old_id),
    ).fetchone()
    if exists is None:
        conn.execute(
            "INSERT INTO edges(bank_id, src_fact_id, dst_fact_id, kind, weight, meta) VALUES (?,?,?,?,?,?)",
            (bank_id, new_fact_id, old_id, "supersedes", 1.0, "{}"),
        )
    db.audit(
        conn,
        "supersede",
        actor="user",
        target_type="fact",
        target_id=old_id,
        detail={"by": new_fact_id, "policy": "review_approve"},
    )
    if new_summary_id is not None:
        from .retain import _supersede_summaries_for_fact

        _supersede_summaries_for_fact(conn, bank_id, old_row, int(new_summary_id), new_summary_trust, now)
    return True


def review_approve(conn: sqlite3.Connection, target_type: str, target_id: int) -> dict[str, Any]:
    table = "facts" if target_type == "fact" else "summaries"
    row = conn.execute(f"SELECT id, bank_id, trust, status FROM {table} WHERE id=?", (target_id,)).fetchone()
    if row is None:
        raise ValueError(f"{target_type} {target_id} not found")
    now = db.now_ts()
    pending = _pending_for(conn, target_type, target_id)
    if target_type == "fact":
        desired_trust = pending["fact_trust"] if pending is not None else "trusted"
        conn.execute(
            "UPDATE facts SET trust=?, status='active', updated_at=? WHERE id=?",
            (desired_trust, now, target_id),
        )
        if pending is not None:
            if pending["summary_id"] is not None:
                conn.execute(
                    "UPDATE summaries SET trust=?, status='active', updated_at=? WHERE id=?",
                    (pending["summary_trust"], now, int(pending["summary_id"])),
                )
            if pending["old_fact_id"] is not None:
                _supersede_old_fact(
                    conn,
                    pending["bank_id"],
                    int(pending["old_fact_id"]),
                    target_id,
                    int(pending["summary_id"]) if pending["summary_id"] is not None else None,
                    pending["summary_trust"],
                    now,
                )
            conn.execute(
                "UPDATE pending_reviews SET status='approved', resolved_at=? WHERE id=?",
                (now, int(pending["id"])),
            )
        else:
            for edge in conn.execute(
                "SELECT dst_fact_id FROM edges WHERE src_fact_id=? AND kind='supersedes'", (target_id,)
            ).fetchall():
                _supersede_old_fact(conn, row["bank_id"], int(edge["dst_fact_id"]), target_id, None, "trusted", now)
    else:
        desired_trust = pending["summary_trust"] if pending is not None else "trusted"
        conn.execute(
            "UPDATE summaries SET trust=?, status='active', updated_at=? WHERE id=?",
            (desired_trust, now, target_id),
        )
        if pending is not None:
            conn.execute(
                "UPDATE facts SET trust=?, status='active', updated_at=? WHERE id=?",
                (pending["fact_trust"], now, int(pending["fact_id"])),
            )
            if pending["old_fact_id"] is not None:
                _supersede_old_fact(
                    conn,
                    pending["bank_id"],
                    int(pending["old_fact_id"]),
                    int(pending["fact_id"]),
                    target_id,
                    desired_trust,
                    now,
                )
            conn.execute(
                "UPDATE pending_reviews SET status='approved', resolved_at=? WHERE id=?",
                (now, int(pending["id"])),
            )
    db.audit(
        conn,
        "promote",
        actor="user",
        target_type=target_type,
        target_id=target_id,
        detail={"from": row["trust"], "pending_review": pending is not None},
    )
    return {"type": target_type, "id": target_id, "trust": desired_trust, "status": "active"}


def review_reject(conn: sqlite3.Connection, target_type: str, target_id: int) -> dict[str, Any]:
    table = "facts" if target_type == "fact" else "summaries"
    row = conn.execute(f"SELECT id, trust, status FROM {table} WHERE id=?", (target_id,)).fetchone()
    if row is None:
        raise ValueError(f"{target_type} {target_id} not found")
    now = db.now_ts()
    pending = _pending_for(conn, target_type, target_id)
    if table == "facts":
        conn.execute(
            "UPDATE facts SET status='retracted', pinned=0, updated_at=? WHERE id=?",
            (now, target_id),
        )
        if pending is not None and pending["summary_id"] is not None:
            conn.execute(
                "UPDATE summaries SET status='retracted', updated_at=? WHERE id=?",
                (now, int(pending["summary_id"])),
            )
    else:
        conn.execute(
            "UPDATE summaries SET status='retracted', updated_at=? WHERE id=?",
            (now, target_id),
        )
        if pending is not None:
            conn.execute(
                "UPDATE facts SET status='retracted', pinned=0, updated_at=? WHERE id=?",
                (now, int(pending["fact_id"])),
            )
    if pending is not None:
        conn.execute(
            "UPDATE pending_reviews SET status='rejected', resolved_at=? WHERE id=?",
            (now, int(pending["id"])),
        )
    db.audit(
        conn,
        "retract",
        actor="user",
        target_type=target_type,
        target_id=target_id,
        detail={"from": row["status"], "pending_review": pending is not None},
    )
    return {"type": target_type, "id": target_id, "status": "retracted"}


def parse_source_ids(value: Any) -> list[int]:
    if isinstance(value, list):
        return [int(x) for x in value]
    try:
        data = json.loads(value or "[]")
        return [int(x) for x in data]
    except (ValueError, TypeError):
        return []
