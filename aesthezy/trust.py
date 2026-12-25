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
        out.append(
            {
                "type": "fact",
                "id": int(row["id"]),
                "text": row["text"],
                "category": row["category"],
                "trust": row["trust"],
                "status": row["status"],
                "created_at": row["created_at"],
            }
        )
    for row in conn.execute(
        "SELECT id, text, category, trust, status, created_at FROM summaries "
        "WHERE bank_id=? AND (status='quarantined' OR trust='quarantined') ORDER BY id",
        (bank_id,),
    ):
        out.append(
            {
                "type": "summary",
                "id": int(row["id"]),
                "text": row["text"],
                "category": row["category"],
                "trust": row["trust"],
                "status": row["status"],
                "created_at": row["created_at"],
            }
        )
    return out


def review_approve(conn: sqlite3.Connection, target_type: str, target_id: int) -> dict[str, Any]:
    table = "facts" if target_type == "fact" else "summaries"
    row = conn.execute(f"SELECT id, trust, status FROM {table} WHERE id=?", (target_id,)).fetchone()
    if row is None:
        raise ValueError(f"{target_type} {target_id} not found")
    conn.execute(
        f"UPDATE {table} SET trust='trusted', status='active', updated_at=? WHERE id=?",
        (db.now_ts(), target_id),
    )
    db.audit(conn, "promote", actor="user", target_type=target_type, target_id=target_id, detail={"from": row["trust"]})
    return {"type": target_type, "id": target_id, "trust": "trusted", "status": "active"}


def review_reject(conn: sqlite3.Connection, target_type: str, target_id: int) -> dict[str, Any]:
    table = "facts" if target_type == "fact" else "summaries"
    row = conn.execute(f"SELECT id, trust, status FROM {table} WHERE id=?", (target_id,)).fetchone()
    if row is None:
        raise ValueError(f"{target_type} {target_id} not found")
    if table == "facts":
        conn.execute(
            "UPDATE facts SET status='retracted', pinned=0, updated_at=? WHERE id=?",
            (db.now_ts(), target_id),
        )
    else:
        conn.execute(
            "UPDATE summaries SET status='retracted', updated_at=? WHERE id=?",
            (db.now_ts(), target_id),
        )
    db.audit(conn, "retract", actor="user", target_type=target_type, target_id=target_id, detail={"from": row["status"]})
    return {"type": target_type, "id": target_id, "status": "retracted"}


def parse_source_ids(value: Any) -> list[int]:
    if isinstance(value, list):
        return [int(x) for x in value]
    try:
        data = json.loads(value or "[]")
        return [int(x) for x in data]
    except (ValueError, TypeError):
        return []
