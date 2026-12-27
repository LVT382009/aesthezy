"""Retain pipeline: redact -> load existing memories -> LLM summarize/categorize/extract/ops -> store."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from . import config, db, index, trust, undo
from .embed import get_embedder
from .llm import LLMClient, LLMError
from .redact import redact_obj, redact_text
from .summarize import group_messages, summarize_messages
from .util import sha256_text


class RetainError(RuntimeError):
    pass


_MULTI_VALUED = (
    "prefer", "like", "love", "hate", "use", "using", "has", "have", "want", "need", "know",
    "speak", "enjoy", "learn", "study", "read", "play", "own", "support", "contain", "include",
    "work_on", "works_on", "thích", "dùng", "có", "học",
)
_FUNCTIONAL = (
    "live", "located", "born", "birthday", "age", "work_at", "works_at", "works at", "employ",
    "job", "salary", "address", "city", "country", "name", "is ", "is_", "equals", "favorite",
    "favourite", "deadline", "version", "email", "phone", "married", "owner", "ceo", "capital",
    "sống", "ở", "là", "tên", "sinh", "tuổi",
)
_NEG_RE = re.compile(r"(?i)\b(not|no|never|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|không|chưa|chẳng|đừng)\b")


def _legacy_write_gate(text: str) -> tuple[bool, float]:
    t = (text or "").strip()
    words = t.split()
    p = 0.8
    low = t.lower()
    identifier_like = bool(
        re.fullmatch(r"[A-Z]{2,}_\d+", t)
        or re.fullmatch(r"[\w-]+\.(?:py|js|ts|json|md|txt|onnx|db)", t)
        or re.fullmatch(r"\d+\.\d+(?:\.\d+)?", t)
        or re.fullmatch(r"\d{4}-\d{2}-\d{2}", t)
        or re.match(r"https?://", t)
    )
    if identifier_like:
        p = 0.85
    elif len(words) < 3:
        p = 0.15
    elif t.endswith("?") or re.match(r"^(what|who|where|when|why|how|do|does|did|can|could|is|are|was|were|will|would|should|ai|sao|thế nào|tại sao|khi nào|ở đâu|có phải)\b", low):
        p = 0.2
    elif any(m in low for m in ("let me think", "maybe ", "perhaps", "i'm not sure", "hmm", "wait,", "actually, i think")):
        p = 0.3
    elif low.startswith("traceback") or "exit code" in low or low.startswith("stdout") or low.startswith("stderr"):
        p = 0.25
    return p >= 0.7, p


def _same_entity_version_change(old_obj: str, new_obj: str) -> bool:
    a = re.findall(r"[a-z0-9]+", old_obj.lower())
    b = re.findall(r"[a-z0-9]+", new_obj.lower())
    if not a or not b or a[0] != b[0] or a == b:
        return False
    return any(ch.isdigit() for ch in old_obj + new_obj)


def _default_trust(actor: str, kind: str) -> str:
    if kind in ("tool", "doc") or actor == "tool":
        return "untrusted"
    return "trusted"


def normalize_messages(payload: Any, defaults: dict[str, Any] | None = None, tz: Any = None) -> list[dict[str, Any]]:
    defaults = defaults or {}
    if isinstance(payload, (str, dict)):
        payload = [payload]
    if not isinstance(payload, list):
        raise RetainError("messages must be a string, dict, or list")
    out: list[dict[str, Any]] = []
    for item in payload:
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, dict):
            raise RetainError("each message must be a string or object")
        text = item.get("text")
        if text is None:
            text = item.get("content")
        if text is None or str(text).strip() == "":
            continue
        actor = str(item.get("actor") or defaults.get("actor") or "user")
        kind = str(item.get("kind") or defaults.get("kind") or "message")
        if kind not in ("message", "doc", "tool", "note"):
            kind = "message"
        trust_level = item.get("trust") or defaults.get("trust") or _default_trust(actor, kind)
        if trust_level not in ("trusted", "untrusted", "quarantined"):
            trust_level = _default_trust(actor, kind)
        ts = db.parse_ts(item.get("ts", defaults.get("ts")), tz=tz)
        session_id = item.get("session_id", defaults.get("session_id"))
        out.append(
            {
                "text": str(text),
                "actor": actor,
                "kind": kind,
                "trust": trust_level,
                "ts": ts,
                "session_id": str(session_id) if session_id not in (None, "") else None,
            }
        )
    return out


def _normalize_entity(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def _resolve_entity(conn: sqlite3.Connection, bank_id: str, name: str, now: int) -> int:
    canonical = _normalize_entity(name)
    row = conn.execute(
        "SELECT id, aliases FROM entities WHERE bank_id=? AND canonical_name=?",
        (bank_id, canonical),
    ).fetchone()
    if row is not None:
        return int(row["id"])
    for r in conn.execute("SELECT id, aliases FROM entities WHERE bank_id=?", (bank_id,)):
        try:
            aliases = json.loads(r["aliases"] or "[]")
        except ValueError:
            aliases = []
        if any(_normalize_entity(a) == canonical for a in aliases):
            return int(r["id"])
    cur = conn.execute(
        "INSERT INTO entities(bank_id, name, canonical_name, aliases, summary, created_at) VALUES (?,?,?,?,?,?)",
        (bank_id, name.strip(), canonical, "[]", None, now),
    )
    return int(cur.lastrowid)


def _update_entity_summary(conn: sqlite3.Connection, entity_id: int) -> None:
    rows = conn.execute(
        "SELECT f.text FROM fact_entities fe JOIN facts f ON f.id = fe.fact_id "
        "WHERE fe.entity_id=? AND f.status='active' ORDER BY f.id DESC LIMIT 3",
        (entity_id,),
    ).fetchall()
    if rows:
        summary = " | ".join(r["text"] for r in rows)[:400]
        conn.execute("UPDATE entities SET summary=? WHERE id=?", (summary, entity_id))


def _add_edge(conn: sqlite3.Connection, bank_id: str, src: int, dst: int, kind: str, weight: float = 1.0, meta: dict | None = None) -> None:
    if src == dst:
        return
    exists = conn.execute(
        "SELECT 1 FROM edges WHERE bank_id=? AND src_fact_id=? AND dst_fact_id=? AND kind=?",
        (bank_id, src, dst, kind),
    ).fetchone()
    if exists:
        return
    conn.execute(
        "INSERT INTO edges(bank_id, src_fact_id, dst_fact_id, kind, weight, meta) VALUES (?,?,?,?,?,?)",
        (bank_id, src, dst, kind, weight, json.dumps(meta or {}, ensure_ascii=False)),
    )


def _parse_target_ref(ref: Any) -> tuple[str, int] | None:
    if not ref:
        return None
    s = str(ref).strip().lower()
    if ":" in s:
        kind, _, num = s.partition(":")
        try:
            return kind.strip(), int(num.strip())
        except ValueError:
            return None
    try:
        return "fact", int(s)
    except ValueError:
        return None


def _preflight_llm(llm: Any, conn: sqlite3.Connection) -> None:
    """Verify the LLM model actually responds before doing any work."""
    if not bool(config.get_setting(conn, "llm.preflight", True)):
        return
    ping = getattr(llm, "ping", None)
    if ping is None:
        return
    try:
        ping()
    except LLMError as exc:
        raise RetainError(f"LLM preflight check failed: {exc}") from exc
    except Exception as exc:
        raise RetainError(f"LLM preflight check failed: {exc}") from exc


def _load_existing_memories(
    conn: sqlite3.Connection,
    bank_id: str,
    embedder: Any,
    group: list[dict[str, Any]],
    max_facts: int = 30,
    max_summaries: int = 5,
) -> list[dict[str, Any]]:
    """Load active facts/summaries relevant to this group so the LLM can add/update/merge/skip."""
    query_text = " ".join(str(m.get("text") or "") for m in group)[:2000].strip()
    qvec = None
    if query_text:
        try:
            qvec = embedder.encode([query_text])[0]
        except Exception:
            qvec = None

    existing: list[dict[str, Any]] = []
    active_facts = int(
        conn.execute(
            "SELECT count(*) FROM facts WHERE bank_id=? AND status='active' AND trust != 'quarantined'",
            (bank_id,),
        ).fetchone()[0]
    )
    facts: list[dict[str, Any]] = []
    if active_facts <= max_facts:
        rows = conn.execute(
            "SELECT * FROM facts WHERE bank_id=? AND status='active' AND trust != 'quarantined' ORDER BY id",
            (bank_id,),
        ).fetchall()
        facts = [dict(r) for r in rows]
    else:
        seen: set[int] = set()
        if qvec is not None:
            try:
                for fid, _dist in index.search_facts(conn, bank_id, qvec, k=max_facts * 3):
                    if fid in seen:
                        continue
                    row = conn.execute("SELECT * FROM facts WHERE id=? AND bank_id=?", (fid, bank_id)).fetchone()
                    if row is None or row["status"] != "active" or row["trust"] == "quarantined":
                        continue
                    seen.add(fid)
                    facts.append(dict(row))
                    if len(facts) >= max_facts:
                        break
            except Exception:
                pass
        for row in conn.execute(
            "SELECT * FROM facts WHERE bank_id=? AND status='active' AND trust='trusted' AND pinned=1 ORDER BY id LIMIT ?",
            (bank_id, max_facts),
        ):
            if int(row["id"]) not in seen:
                seen.add(int(row["id"]))
                facts.append(dict(row))
        facts = facts[:max_facts]
    for f in facts:
        existing.append(
            {
                "type": "fact",
                "id": int(f["id"]),
                "text": f["text"],
                "category": f["category"],
                "network": f["network"],
                "trust": f["trust"],
                "ts": f["mentioned_at"] or f["valid_from"] or f["created_at"],
            }
        )

    active_summaries = int(
        conn.execute(
            "SELECT count(*) FROM summaries WHERE bank_id=? AND status='active' AND trust != 'quarantined'",
            (bank_id,),
        ).fetchone()[0]
    )
    summaries: list[dict[str, Any]] = []
    if active_summaries <= max_summaries:
        rows = conn.execute(
            "SELECT * FROM summaries WHERE bank_id=? AND status='active' AND trust != 'quarantined' ORDER BY id",
            (bank_id,),
        ).fetchall()
        summaries = [dict(r) for r in rows]
    elif qvec is not None:
        seen_s: set[int] = set()
        try:
            for sid, _dist in index.search_summaries(conn, bank_id, qvec, k=max_summaries * 3):
                if sid in seen_s:
                    continue
                row = conn.execute("SELECT * FROM summaries WHERE id=? AND bank_id=?", (sid, bank_id)).fetchone()
                if row is None or row["status"] != "active" or row["trust"] == "quarantined":
                    continue
                seen_s.add(sid)
                summaries.append(dict(row))
                if len(summaries) >= max_summaries:
                    break
        except Exception:
            pass
    for s in summaries:
        existing.append(
            {
                "type": "summary",
                "id": int(s["id"]),
                "text": s["text"],
                "category": s["category"],
                "network": None,
                "trust": s["trust"],
                "ts": s["valid_from"] or s["created_at"],
            }
        )
    return existing


def _supersede_summaries_for_fact(
    conn: sqlite3.Connection,
    bank_id: str,
    old_row: sqlite3.Row,
    new_summary_id: int | None,
    new_summary_trust: str,
    now: int,
) -> list[int]:
    """Mark active summaries that still state the outdated fact as superseded by the new summary."""
    if new_summary_id is None:
        return []
    old_obj = str(old_row["object"] or "").strip().lower()
    old_text = " ".join(str(old_row["text"] or "").lower().split())
    if len(old_obj) < 3 and len(old_text) < 8:
        return []
    obj_re = re.compile(r"(?<!\w)" + re.escape(old_obj) + r"(?!\w)") if len(old_obj) >= 3 else None
    superseded: list[int] = []
    new_summary = conn.execute(
        "SELECT valid_from FROM summaries WHERE id=?", (new_summary_id,)
    ).fetchone()
    valid_to = int(new_summary["valid_from"]) if new_summary and new_summary["valid_from"] is not None else now
    rows = conn.execute(
        "SELECT id, text, trust FROM summaries WHERE bank_id=? AND status='active' AND id != ?",
        (bank_id, new_summary_id),
    ).fetchall()
    for s in rows:
        if new_summary_trust != "trusted" and s["trust"] == "trusted":
            continue
        stext = " ".join(str(s["text"] or "").lower().split())
        match = bool(obj_re and obj_re.search(stext)) or (len(old_text) >= 8 and old_text in stext)
        if not match:
            continue
        conn.execute(
            "UPDATE summaries SET status='superseded', superseded_by=?, valid_to=?, updated_at=? WHERE id=?",
            (new_summary_id, valid_to, now, int(s["id"])),
        )
        db.audit(
            conn,
            "supersede",
            actor="llm",
            target_type="summary",
            target_id=int(s["id"]),
            detail={"by": new_summary_id, "policy": "llm_update", "fact": int(old_row["id"])},
        )
        superseded.append(int(s["id"]))
    return superseded


def _technical_identifiers(text: str) -> set[str]:
    pattern = re.compile(
        r"(?:[A-Z]{2,}_\d+|[\w-]+\.(?:py|js|ts|json|md|txt|onnx|db)|\d+\.\d+(?:\.\d+)?|\d{4}-\d{2}-\d{2}|https?://\S+)"
    )
    return set(pattern.findall(text or ""))


def _fact_valid_from(conn: sqlite3.Connection, fact_id: int, fallback: int) -> int:
    row = conn.execute("SELECT valid_from, mentioned_at FROM facts WHERE id=?", (fact_id,)).fetchone()
    if row is not None:
        if row["valid_from"] is not None:
            return int(row["valid_from"])
        if row["mentioned_at"] is not None:
            return int(row["mentioned_at"])
    return fallback


def _apply_supersede(
    conn: sqlite3.Connection,
    bank_id: str,
    old_row: sqlite3.Row,
    new_id: int,
    new_trust: str,
    now: int,
    policy: str,
    actor: str = "llm",
    new_summary_id: int | None = None,
    new_summary_trust: str = "trusted",
) -> str:
    """Apply the trust policy when new_id supersedes old_row. Returns the outcome."""
    old_id = int(old_row["id"])
    if new_trust != "trusted" and old_row["trust"] == "trusted":
        conn.execute(
            "UPDATE facts SET trust='quarantined', status='quarantined', updated_at=? WHERE id=?",
            (now, new_id),
        )
        db.audit(
            conn,
            "quarantine",
            actor="system",
            target_type="fact",
            target_id=new_id,
            detail={"reason": "untrusted_vs_trusted", "old_id": old_id},
        )
        return "quarantined_new"
    if new_trust != "trusted" and old_row["trust"] != "trusted":
        _add_edge(conn, bank_id, new_id, old_id, "contradicts")
        db.audit(
            conn,
            "contradiction",
            actor="system",
            target_type="fact",
            target_id=new_id,
            detail={"old_id": old_id, "policy": "both_untrusted"},
        )
        return "contradicts"
    valid_to = _fact_valid_from(conn, new_id, now)
    conn.execute(
        "UPDATE facts SET status='superseded', valid_to=?, invalidated_at=?, superseded_by=?, pinned=0, updated_at=? WHERE id=?",
        (valid_to, now, new_id, now, old_id),
    )
    _add_edge(conn, bank_id, new_id, old_id, "supersedes")
    db.audit(
        conn,
        "supersede",
        actor=actor,
        target_type="fact",
        target_id=old_id,
        detail={"by": new_id, "policy": policy, "old_trust": old_row["trust"]},
    )
    _supersede_summaries_for_fact(conn, bank_id, old_row, new_summary_id, new_summary_trust, now)
    return "superseded"


def retain(
    conn: sqlite3.Connection,
    payload: Any,
    bank_id: str = "default",
    *,
    embedder: Any = None,
    llm: LLMClient | None = None,
    offline: bool | None = None,
    categories: list[str] | None = None,
    defaults: dict[str, Any] | None = None,
    preflight: bool = True,
) -> dict[str, Any]:
    llm = llm or LLMClient(conn, offline=offline)
    if not llm.enabled:
        raise RetainError(
            "LLM provider is required for retain (raw messages are never stored). "
            "Configure llm.base_url + llm.model (+ llm.api_key) in ~/.aesthezy/config.json "
            "or env AESTHEZY_LLM_BASE_URL / AESTHEZY_LLM_MODEL / AESTHEZY_LLM_API_KEY."
        )
    tz = config.get_timezone(conn)
    messages = normalize_messages(payload, defaults, tz=tz)
    if not messages:
        raise RetainError("no non-empty messages to retain")

    embedder = embedder or get_embedder(conn)
    index.ensure_model(conn, str(embedder.model_id))
    categories = categories or config.get_categories(conn)
    redact_email = bool(config.get_setting(conn, "redact.email", True))
    redact_phone = bool(config.get_setting(conn, "redact.phone", False))
    batch_messages = int(config.get_setting(conn, "llm.batch_messages", 20))
    max_input_tokens = int(config.get_setting(conn, "llm.max_input_tokens", 6000))
    dedup_max_distance = float(config.get_setting(conn, "dedup.max_distance", 0.15))
    existing_max_facts = int(config.get_setting(conn, "retain.existing_max_facts", 30))
    existing_max_summaries = int(config.get_setting(conn, "retain.existing_max_summaries", 5))
    review_updates = bool(config.get_setting(conn, "retain.review_updates", False))
    update_min_confidence = float(config.get_setting(conn, "retain.update_min_confidence", 0.0))

    prepared: list[dict[str, Any]] = []
    for m in messages:
        red, spans = redact_text(m["text"], email=redact_email, phone=redact_phone)
        h = sha256_text(red)
        prepared.append({**m, "redacted": red, "spans": spans, "content_hash": h})

    existing_keys: set[tuple[str, str, str]] = set()
    for m in prepared:
        key = (m["content_hash"], m["session_id"] or "", m["actor"])
        row = conn.execute(
            "SELECT id FROM sources WHERE bank_id=? AND content_hash=? "
            "AND COALESCE(session_id,'')=? AND COALESCE(actor,'')=?",
            (bank_id, key[0], key[1], key[2]),
        ).fetchone()
        if row is not None:
            existing_keys.add(key)
    seen_keys = set(existing_keys)
    new_messages: list[dict[str, Any]] = []
    for m in prepared:
        key = (m["content_hash"], m["session_id"] or "", m["actor"])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        new_messages.append({**m, "text": m["redacted"]})
    if not new_messages:
        return {
            "skipped": True,
            "summary_id": None,
            "fact_ids": [],
            "merged_fact_ids": [],
            "superseded_fact_ids": [],
            "skipped_fact_ids": [],
            "sources": [],
            "reason": "all messages already retained",
        }

    if preflight:
        _preflight_llm(llm, conn)

    groups = group_messages(new_messages, batch_messages=batch_messages)

    # LLM calls happen BEFORE any DB write: if the LLM fails, nothing is written.
    extractions: list[dict[str, Any]] = []
    for group in groups:
        existing = _load_existing_memories(
            conn, bank_id, embedder, group, max_facts=existing_max_facts, max_summaries=existing_max_summaries
        )
        try:
            result = summarize_messages(llm, group, categories, max_input_tokens=max_input_tokens, existing=existing, tz=tz)
        except LLMError as exc:
            raise RetainError(str(exc)) from exc
        except Exception as exc:
            raise RetainError(f"LLM extraction failed: {exc}") from exc
        result = redact_obj(result, email=redact_email, phone=redact_phone)
        extractions.append(result)

    now = db.now_ts()
    summary_ids: list[int] = []
    fact_ids: list[int] = []
    merged_fact_ids: list[int] = []
    superseded_fact_ids: list[int] = []
    skipped_fact_ids: list[int] = []
    review_pending_fact_ids: list[int] = []
    source_ids_all: list[int] = []
    before_state = undo.snapshot_bank(conn, bank_id)
    retain_op_id: int | None = None
    with conn:
        db.ensure_bank(conn, bank_id)
        for group, result in zip(groups, extractions):
            group_sources: list[int] = []
            for m in group:
                cur = conn.execute(
                    "INSERT INTO sources(bank_id, ts, actor, kind, session_id, trust, content_hash, meta, created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        bank_id,
                        m["ts"],
                        m["actor"],
                        m["kind"],
                        m["session_id"],
                        m["trust"],
                        m["content_hash"],
                        json.dumps({"redactions": len(m["spans"])}, ensure_ascii=False),
                        now,
                    ),
                )
                sid = int(cur.lastrowid)
                group_sources.append(sid)
                for sp in m["spans"]:
                    conn.execute(
                        "INSERT INTO redactions(source_id, kind, span_start, span_end, created_at) VALUES (?,?,?,?,?)",
                        (sid, sp["kind"], sp["span_start"], sp["span_end"], now),
                    )
            source_ids_all.extend(group_sources)
            group_trust = trust.min_trust([m["trust"] for m in group])
            valid_from = min(m["ts"] for m in group)
            valid_to = max(m["ts"] for m in group)
            session_id = group[0].get("session_id")
            scope = "session" if session_id else "window"

            summary_text = result["summary"]
            summary_category = result["category"]
            summary_trust = group_trust
            summary_status = "active"
            inj = trust.scan_injection(summary_text)
            review_group = group_trust == "trusted" and any(
                (f.get("op") in ("update", "merge"))
                and (
                    review_updates
                    or (update_min_confidence > 0 and float(f.get("confidence", 0) or 0) < update_min_confidence)
                )
                for f in result.get("facts", [])
            )
            if inj:
                summary_trust = "quarantined"
                summary_status = "quarantined"
            elif review_group:
                summary_trust = "quarantined"
                summary_status = "quarantined"
            cur = conn.execute(
                "INSERT INTO summaries(bank_id, scope, session_id, category, text, source_ids, model, trust, status, valid_from, valid_to, content_hash, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    bank_id,
                    scope,
                    session_id,
                    summary_category,
                    summary_text,
                    json.dumps(group_sources),
                    llm.model,
                    summary_trust,
                    summary_status,
                    valid_from,
                    valid_to,
                    sha256_text(summary_text),
                    now,
                    now,
                ),
            )
            summary_id = int(cur.lastrowid)
            summary_ids.append(summary_id)
            if inj:
                db.audit(conn, "quarantine", actor="system", target_type="summary", target_id=summary_id, detail={"reason": "injection_scan", "patterns": inj})
            svec = embedder.encode([summary_text])[0]
            index.store_embedding(conn, "summary", summary_id, embedder.model_id, svec, now)
            index.upsert_summary(conn, summary_id, bank_id, svec)
            db.audit(
                conn,
                "summarize",
                actor="llm",
                target_type="summary",
                target_id=summary_id,
                detail={
                    "category": summary_category,
                    "sources": group_sources,
                    "model": llm.model,
                    "trust": summary_trust,
                    "summary_source": result.get("summary_source"),
                    "quote_stats": result.get("quote_stats"),
                },
            )

            last_fact_id: int | None = None
            group_fact_ids: list[int] = []
            resolved_entities: list[tuple[int, str]] = []
            for ent in result.get("entities", []):
                eid = _resolve_entity(conn, bank_id, ent["name"], now)
                resolved_entities.append((eid, ent["name"]))
            any_entity_linked = False
            group_pending_count = 0
            for fact in result["facts"]:
                ftext = fact["text"]
                fhash = sha256_text(ftext)
                f_trust = group_trust
                f_status = "active"
                f_inj = trust.scan_injection(ftext)
                if f_inj:
                    f_trust = "quarantined"
                    f_status = "quarantined"
                op = fact.get("op") or "add"
                op_explicit = bool(fact.get("op_explicit"))
                target_ref = fact.get("target_id")
                if f_inj:
                    op = "add"
                    target_ref = None
                network = fact["network"]
                importance = 0
                if not f_inj and not op_explicit:
                    gate_store, gate_p = _legacy_write_gate(ftext)
                    if not gate_store:
                        db.audit(
                            conn,
                            "write_gate_skip",
                            actor="rule",
                            target_type="fact",
                            target_id=fhash[:16],
                            detail={"p": gate_p, "provider": "rule"},
                        )
                        continue

                # Resolve the target fact for LLM-driven update/merge/skip.
                target_row = None
                target_id_int = None
                if op in ("update", "merge", "skip"):
                    parsed = _parse_target_ref(target_ref)
                    if parsed is None or parsed[0] != "fact":
                        db.audit(conn, "llm_op_fallback", actor="llm", target_type="fact", target_id=target_ref, detail={"op": op, "reason": "target_not_fact"})
                        op = "add"
                        target_ref = None
                    else:
                        row = conn.execute("SELECT * FROM facts WHERE id=? AND bank_id=?", (parsed[1], bank_id)).fetchone()
                        if row is None:
                            db.audit(conn, "llm_op_fallback", actor="llm", target_type="fact", target_id=target_ref, detail={"op": op, "reason": "target_missing"})
                            op = "add"
                            target_ref = None
                        elif row["status"] != "active":
                            db.audit(conn, "llm_op_fallback", actor="llm", target_type="fact", target_id=target_ref, detail={"op": op, "reason": f"target_status_{row['status']}"})
                            op = "add"
                            target_ref = None
                        elif row["trust"] == "quarantined":
                            db.audit(conn, "llm_op_fallback", actor="llm", target_type="fact", target_id=target_ref, detail={"op": op, "reason": "target_quarantined"})
                            op = "add"
                            target_ref = None
                        else:
                            target_row = row
                            target_id_int = int(row["id"])

                # Safety net: never let an update erase a multi-valued fact (both can be true).
                if op == "update" and target_row is not None:
                    pred = str(fact.get("predicate") or target_row["predicate"] or "").strip().lower()
                    multi_valued = any(k in pred for k in _MULTI_VALUED)
                    same_slot = bool(
                        fact.get("subject") and target_row["subject"] and pred
                        and fact["subject"].strip().lower() == target_row["subject"].strip().lower()
                    )
                    diff_obj = bool(
                        fact.get("object") and target_row["object"]
                        and fact["object"].strip().lower() != target_row["object"].strip().lower()
                    )
                    neg_mismatch = bool(_NEG_RE.search(target_row["text"])) != bool(_NEG_RE.search(ftext))
                    same_entity_version = bool(
                        target_row["object"] and fact.get("object")
                        and _same_entity_version_change(str(target_row["object"]), str(fact["object"]))
                    )
                    if multi_valued and same_slot and diff_obj and not neg_mismatch and not same_entity_version:
                        db.audit(conn, "llm_op_fallback", actor="llm", target_type="fact", target_id=target_id_int, detail={"op": "update", "reason": "multi_valued_predicate"})
                        op = "add"
                        target_row = None
                        target_id_int = None

                # Embedding similarity cannot tell "X" from "not X": never merge/skip across a negation flip.
                if op in ("merge", "skip") and target_row is not None:
                    neg_mismatch = bool(_NEG_RE.search(target_row["text"])) != bool(_NEG_RE.search(ftext))
                    if neg_mismatch:
                        db.audit(
                            conn,
                            "llm_op_fallback",
                            actor="llm",
                            target_type="fact",
                            target_id=target_id_int,
                            detail={"op": op, "reason": "negation_mismatch", "new_op": "update"},
                        )
                        op = "update"

                # Updating to the exact same text is a no-op: treat it as skip.
                if op == "update" and target_row is not None:
                    if " ".join(ftext.lower().split()) == " ".join(str(target_row["text"]).lower().split()):
                        op = "skip"

                review_pending = False
                review_op: str | None = None
                review_target = None
                review_reason: str | None = None
                if f_trust == "trusted" and op in ("update", "merge") and target_row is not None:
                    conf = float(fact.get("confidence", 0) or 0)
                    if review_updates:
                        review_pending = True
                        review_reason = "review_updates"
                    elif update_min_confidence > 0 and conf < update_min_confidence:
                        review_pending = True
                        review_reason = "low_confidence"
                if review_pending:
                    review_op = op
                    review_target = target_row
                    f_trust = "quarantined"
                    f_status = "quarantined"
                    op = "add"
                    target_ref = None
                    target_row = None
                    target_id_int = None

                if op == "merge" and target_row is not None:
                    if f_trust != "trusted" and target_row["trust"] == "trusted":
                        db.audit(conn, "llm_op_blocked", actor="llm", target_type="fact", target_id=target_id_int, detail={"op": "merge", "reason": "untrusted_vs_trusted", "new_text_hash": fhash[:16]})
                        continue
                    old_text = str(target_row["text"])
                    rewritten = " ".join(ftext.lower().split()) != " ".join(old_text.lower().split())
                    if rewritten:
                        missing_ids = sorted(_technical_identifiers(old_text) - _technical_identifiers(ftext))
                        if missing_ids:
                            rewritten = False
                            db.audit(
                                conn,
                                "llm_merge_blocked",
                                actor="llm",
                                target_type="fact",
                                target_id=target_id_int,
                                detail={"reason": "identifier_loss", "missing": missing_ids[:10]},
                            )
                    new_trust = "trusted" if f_trust == "trusted" else trust.min_trust([target_row["trust"], f_trust])
                    old_sources = trust.parse_source_ids(target_row["source_ids"])
                    new_sources = sorted(set(old_sources) | set(group_sources))
                    new_conf = max(float(target_row["confidence"] or 0), float(fact["confidence"]))
                    new_mentioned = max(target_row["mentioned_at"] or 0, valid_to)
                    if rewritten:
                        conn.execute(
                            "UPDATE facts SET text=?, content_hash=?, mentioned_at=?, confidence=?, source_ids=?, trust=?, model=?, updated_at=? WHERE id=?",
                            (ftext, fhash, new_mentioned, new_conf, json.dumps(new_sources), new_trust, llm.model, now, target_id_int),
                        )
                        mvec = embedder.encode([ftext])[0]
                        index.store_embedding(conn, "fact", target_id_int, embedder.model_id, mvec, now)
                        index.upsert_fact(conn, target_id_int, bank_id, mvec)
                        low_merged = ftext.lower()
                        for eid, ename in resolved_entities:
                            if ename.lower() in low_merged:
                                conn.execute("INSERT OR IGNORE INTO fact_entities(fact_id, entity_id) VALUES (?,?)", (target_id_int, eid))
                                _update_entity_summary(conn, eid)
                    else:
                        conn.execute(
                            "UPDATE facts SET mentioned_at=?, confidence=?, source_ids=?, trust=?, updated_at=? WHERE id=?",
                            (new_mentioned, new_conf, json.dumps(new_sources), new_trust, now, target_id_int),
                        )
                    db.audit(conn, "llm_merge", actor="llm", target_type="fact", target_id=target_id_int, detail={"rewritten": rewritten, "new_text_hash": fhash[:16], "sources": group_sources, "trust": new_trust})
                    merged_fact_ids.append(target_id_int)
                    continue

                if op == "skip" and target_row is not None:
                    detail = {"text_hash": fhash[:16], "sources": group_sources}
                    old_sources = trust.parse_source_ids(target_row["source_ids"])
                    new_sources = sorted(set(old_sources) | set(group_sources))
                    new_conf = max(float(target_row["confidence"] or 0), float(fact["confidence"]))
                    new_mentioned = (
                        target_row["mentioned_at"] if target_row["mentioned_at"] is not None else valid_to
                    )
                    if f_trust == "trusted" and target_row["trust"] != "trusted":
                        conn.execute(
                            "UPDATE facts SET trust='trusted', status='active', mentioned_at=?, confidence=?, source_ids=?, updated_at=? WHERE id=?",
                            (new_mentioned, new_conf, json.dumps(new_sources), now, target_id_int),
                        )
                        detail["upgraded"] = True
                    elif f_trust == "trusted" and target_row["trust"] == "trusted":
                        conn.execute(
                            "UPDATE facts SET mentioned_at=?, confidence=?, source_ids=?, updated_at=? WHERE id=?",
                            (new_mentioned, new_conf, json.dumps(new_sources), now, target_id_int),
                        )
                    db.audit(conn, "llm_skip", actor="llm", target_type="fact", target_id=target_id_int, detail=detail)
                    skipped_fact_ids.append(target_id_int)
                    continue

                pending_update_target = target_row if op == "update" else None
                handled_ids: set[int] = set()
                if pending_update_target is not None:
                    handled_ids.add(int(pending_update_target["id"]))

                fvec = embedder.encode([ftext])[0]
                nearest = index.search_facts(conn, bank_id, fvec, k=5)

                if op == "add" and not review_pending:
                    # Semantic dedup safety net: cosine distance < threshold AND same slot/hash.
                    merged = False
                    blocked_audit_done = False
                    for cand_id, dist in nearest:
                        if dist >= dedup_max_distance:
                            continue
                        cand = conn.execute("SELECT * FROM facts WHERE id=?", (cand_id,)).fetchone()
                        if cand is None or cand["status"] != "active":
                            continue
                        same_slot = bool(
                            cand["subject"] and cand["predicate"] and fact.get("subject") and fact.get("predicate")
                            and cand["subject"].strip().lower() == fact["subject"].strip().lower()
                            and cand["predicate"].strip().lower() == fact["predicate"].strip().lower()
                        )
                        different_object = bool(
                            cand["object"] and fact.get("object")
                            and cand["object"].strip().lower() != fact["object"].strip().lower()
                        )
                        same_hash = cand["content_hash"] == fhash
                        neg_mismatch = bool(_NEG_RE.search(cand["text"])) != bool(_NEG_RE.search(ftext))
                        if neg_mismatch:
                            continue
                        if not (same_hash or (same_slot and not different_object)):
                            continue
                        cand_trust = cand["trust"]
                        new_trust_in = f_trust
                        if cand_trust == "trusted" and new_trust_in == "quarantined":
                            if not blocked_audit_done:
                                db.audit(
                                    conn,
                                    "dedup_blocked_quarantined",
                                    actor="system",
                                    target_type="fact",
                                    target_id=cand_id,
                                    detail={"distance": round(dist, 4), "new_text_hash": fhash[:16]},
                                )
                                blocked_audit_done = True
                            continue
                        if cand_trust != "trusted" and new_trust_in == "trusted":
                            if not blocked_audit_done:
                                db.audit(
                                    conn,
                                    "dedup_blocked_trust",
                                    actor="system",
                                    target_type="fact",
                                    target_id=cand_id,
                                    detail={"distance": round(dist, 4), "new_text_hash": fhash[:16]},
                                )
                                blocked_audit_done = True
                            continue
                        if cand_trust != new_trust_in and not (
                            cand_trust == "trusted" and new_trust_in == "untrusted"
                        ):
                            continue
                        if cand_trust == "trusted" and new_trust_in == "untrusted":
                            new_trust = "trusted"
                            trust_action = "upgrade"
                            audit_action = "dedup_upgrade"
                        else:
                            new_trust = cand_trust
                            trust_action = "merge"
                            audit_action = "dedup_merge"
                        old_sources = trust.parse_source_ids(cand["source_ids"])
                        new_sources = sorted(set(old_sources) | set(group_sources))
                        new_mentioned = (
                            cand["mentioned_at"] if cand["mentioned_at"] is not None else valid_to
                        )
                        conn.execute(
                            "UPDATE facts SET mentioned_at=?, confidence=?, source_ids=?, trust=?, updated_at=? WHERE id=?",
                            (
                                new_mentioned,
                                max(float(cand["confidence"] or 0), float(fact["confidence"])),
                                json.dumps(new_sources),
                                new_trust,
                                now,
                                cand_id,
                            ),
                        )
                        db.audit(
                            conn,
                            audit_action,
                            actor="system",
                            target_type="fact",
                            target_id=cand_id,
                            detail={
                                "distance": round(dist, 4),
                                "new_text_hash": fhash[:16],
                                "trust_action": trust_action,
                                "cand_trust": cand_trust,
                                "new_trust": new_trust,
                            },
                        )
                        merged = True
                        break
                    if merged:
                        continue

                # Contradiction candidates: same subject+predicate, different object.
                contradictions: list[tuple[sqlite3.Row, str]] = []
                if fact.get("subject") and fact.get("predicate"):
                    pred = str(fact.get("predicate") or "").strip().lower()
                    multi_valued = any(k in pred for k in _MULTI_VALUED)
                    functional = any(k in pred for k in _FUNCTIONAL)
                    for cand in conn.execute(
                        "SELECT * FROM facts WHERE bank_id=? AND status='active' AND subject=? AND predicate=? AND id != ? LIMIT 5",
                        (bank_id, fact["subject"], fact["predicate"], 0),
                    ):
                        if int(cand["id"]) in handled_ids:
                            continue
                        same_object = bool(
                            cand["object"] and fact.get("object")
                            and cand["object"].strip().lower() == fact["object"].strip().lower()
                        )
                        neg_mismatch = bool(_NEG_RE.search(cand["text"])) != bool(_NEG_RE.search(ftext))
                        if same_object and not neg_mismatch:
                            continue
                        if multi_valued and not neg_mismatch:
                            continue
                        if neg_mismatch:
                            contradictions.append((cand, "negation"))
                            continue
                        slot_conflict = bool(
                            cand["object"] and fact.get("object")
                            and cand["object"].strip().lower() != fact["object"].strip().lower()
                            and functional and not multi_valued
                        )
                        if slot_conflict:
                            contradictions.append((cand, "slot_conflict"))

                cur = conn.execute(
                    "INSERT INTO facts(bank_id, network, category, text, subject, predicate, object, valid_from, valid_to, mentioned_at, confidence, importance, pinned, trust, status, source_ids, parent_fact_ids, extractor, model, content_hash, created_at, updated_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        bank_id,
                        network,
                        fact["category"],
                        ftext,
                        fact.get("subject"),
                        fact.get("predicate"),
                        fact.get("object"),
                        None if fact.get("valid_from_invalid") else (fact.get("valid_from") or valid_from),
                        None,
                        valid_to,
                        float(fact["confidence"]),
                        importance,
                        0,
                        f_trust,
                        f_status,
                        json.dumps(group_sources),
                        "[]",
                        "llm",
                        llm.model,
                        fhash,
                        now,
                        now,
                    ),
                )
                fid = int(cur.lastrowid)
                fact_ids.append(fid)
                group_fact_ids.append(fid)
                index.store_embedding(conn, "fact", fid, embedder.model_id, fvec, now)
                index.upsert_fact(conn, fid, bank_id, fvec)

                if review_pending and review_target is not None:
                    old_id = int(review_target["id"])
                    _add_edge(conn, bank_id, fid, old_id, "supersedes")
                    pending_summary_id = None if inj else summary_id
                    conn.execute(
                        "INSERT INTO pending_reviews(bank_id, fact_id, summary_id, old_fact_id, fact_trust, "
                        "summary_trust, reason, created_at) VALUES (?,?,?,?,?,?,?,?)",
                        (
                            bank_id,
                            fid,
                            pending_summary_id,
                            old_id,
                            group_trust,
                            group_trust,
                            review_reason or "review_updates",
                            now,
                        ),
                    )
                    db.audit(
                        conn,
                        "review_pending",
                        actor="system",
                        target_type="fact",
                        target_id=fid,
                        detail={
                            "op": review_op,
                            "old_fact_id": old_id,
                            "summary_id": pending_summary_id,
                            "reason": review_reason,
                        },
                    )
                    review_pending_fact_ids.append(fid)
                    group_pending_count += 1

                update_outcome = None
                if pending_update_target is not None:
                    update_outcome = _apply_supersede(
                        conn,
                        bank_id,
                        pending_update_target,
                        fid,
                        f_trust,
                        now,
                        "llm_update",
                        actor="llm",
                        new_summary_id=summary_id,
                        new_summary_trust=summary_trust,
                    )
                    if update_outcome == "quarantined_new":
                        f_trust = "quarantined"
                        f_status = "quarantined"
                    elif update_outcome == "superseded":
                        superseded_fact_ids.append(int(pending_update_target["id"]))

                if f_inj:
                    db.audit(
                        conn,
                        "quarantine",
                        actor="system",
                        target_type="fact",
                        target_id=fid,
                        detail={"reason": "injection_scan", "patterns": f_inj},
                    )

                # Apply contradiction policy by trust (add path, or update that superseded its target).
                if not review_pending and (op == "add" or update_outcome == "superseded"):
                    for cand, _rel in contradictions:
                        old_trust = cand["trust"]
                        old_id = int(cand["id"])
                        if f_trust == "trusted" and old_trust != "trusted":
                            conn.execute(
                                "UPDATE facts SET status='superseded', valid_to=?, invalidated_at=?, superseded_by=?, pinned=0, updated_at=? WHERE id=?",
                                (_fact_valid_from(conn, fid, now), now, fid, now, old_id),
                            )
                            _add_edge(conn, bank_id, fid, old_id, "supersedes")
                            db.audit(conn, "supersede", actor="system", target_type="fact", target_id=old_id, detail={"by": fid, "policy": "trusted_over_untrusted"})
                            _supersede_summaries_for_fact(conn, bank_id, cand, summary_id, summary_trust, now)
                        elif f_trust != "trusted" and old_trust == "trusted":
                            conn.execute(
                                "UPDATE facts SET trust='quarantined', status='quarantined', updated_at=? WHERE id=?",
                                (now, fid),
                            )
                            f_trust = "quarantined"
                            f_status = "quarantined"
                            db.audit(conn, "quarantine", actor="system", target_type="fact", target_id=fid, detail={"reason": "untrusted_vs_trusted", "old_id": old_id})
                        elif f_trust == "trusted" and old_trust == "trusted":
                            if valid_to >= (cand["mentioned_at"] or 0):
                                conn.execute(
                                    "UPDATE facts SET status='superseded', valid_to=?, invalidated_at=?, superseded_by=?, pinned=0, updated_at=? WHERE id=?",
                                    (_fact_valid_from(conn, fid, now), now, fid, now, old_id),
                                )
                                _add_edge(conn, bank_id, fid, old_id, "supersedes")
                                db.audit(conn, "supersede", actor="system", target_type="fact", target_id=old_id, detail={"by": fid, "policy": "recency"})
                                _supersede_summaries_for_fact(conn, bank_id, cand, summary_id, summary_trust, now)
                            else:
                                conn.execute(
                                    "UPDATE facts SET status='superseded', valid_to=?, invalidated_at=?, superseded_by=?, updated_at=? WHERE id=?",
                                    (_fact_valid_from(conn, old_id, now), now, old_id, now, fid),
                                )
                                _add_edge(conn, bank_id, old_id, fid, "supersedes")
                                db.audit(conn, "supersede", actor="system", target_type="fact", target_id=fid, detail={"by": old_id, "policy": "recency"})
                        else:
                            _add_edge(conn, bank_id, fid, old_id, "contradicts")
                            db.audit(conn, "contradiction", actor="system", target_type="fact", target_id=fid, detail={"old_id": old_id, "policy": "both_untrusted"})

                # Entities: link only those mentioned in this fact; fallback to all on the first fact.
                low_text = ftext.lower()
                entity_ids: list[int] = []
                for eid, ename in resolved_entities:
                    if ename.lower() in low_text:
                        entity_ids.append(eid)
                if not entity_ids and not any_entity_linked and resolved_entities:
                    entity_ids = [eid for eid, _ in resolved_entities]
                for eid in set(entity_ids):
                    conn.execute("INSERT OR IGNORE INTO fact_entities(fact_id, entity_id) VALUES (?,?)", (fid, eid))
                    any_entity_linked = True
                for eid in set(entity_ids):
                    _update_entity_summary(conn, eid)

                # Links.
                if last_fact_id is not None:
                    _add_edge(conn, bank_id, last_fact_id, fid, "temporal")
                for cand_id, dist in nearest[:3]:
                    if cand_id != fid and dist < 0.4:
                        _add_edge(conn, bank_id, fid, cand_id, "semantic", weight=round(1.0 - dist, 4))
                if entity_ids:
                    placeholders = ",".join("?" for _ in set(entity_ids))
                    for r in conn.execute(
                        f"SELECT DISTINCT fact_id FROM fact_entities WHERE entity_id IN ({placeholders}) AND fact_id != ? LIMIT 3",
                        (*set(entity_ids), fid),
                    ):
                        _add_edge(conn, bank_id, fid, int(r["fact_id"]), "entity")
                low = ftext.lower()
                if last_fact_id is not None and any(k in low for k in ("because", " so ", "after ", "vì ", "nên ")):
                    _add_edge(conn, bank_id, last_fact_id, fid, "causal")

                last_fact_id = fid
                db.audit(
                    conn,
                    "extract",
                    actor="llm",
                    target_type="fact",
                    target_id=fid,
                    detail={"network": network, "category": fact["category"], "trust": f_trust, "model": llm.model, "op": op},
                )

            if review_group and group_pending_count == 0 and not inj:
                conn.execute(
                    "UPDATE summaries SET trust=?, status='active', updated_at=? WHERE id=?",
                    (group_trust, now, summary_id),
                )
            db.audit(
                conn,
                "retain",
                actor="user",
                target_type="summary",
                target_id=summary_id,
                detail={"facts": group_fact_ids, "sources": group_sources, "category": summary_category},
            )
        retain_op_id = undo.record_retain_op(conn, bank_id, before_state, now)

    return {
        "skipped": False,
        "summary_id": summary_ids[0] if summary_ids else None,
        "summary_ids": summary_ids,
        "fact_ids": fact_ids,
        "merged_fact_ids": merged_fact_ids,
        "superseded_fact_ids": superseded_fact_ids,
        "skipped_fact_ids": skipped_fact_ids,
        "review_pending_fact_ids": review_pending_fact_ids,
        "sources": source_ids_all,
        "retain_op_id": retain_op_id,
    }


def ingest_file(
    conn: sqlite3.Connection,
    path: str | Path,
    bank_id: str = "default",
    *,
    embedder: Any = None,
    llm: LLMClient | None = None,
    offline: bool | None = None,
    preflight: bool = True,
    continue_on_error: bool = False,
) -> dict[str, Any]:
    """Batch ingest JSONL: each line is a message or {session_id, messages:[...]}."""
    p = Path(path)
    if not p.exists():
        raise RetainError(f"file not found: {p}")
    llm = llm or LLMClient(conn, offline=offline)
    if not llm.enabled:
        raise RetainError("LLM provider is required for retain/ingest (raw messages are never stored).")
    embedder = embedder or get_embedder(conn)

    sessions: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    loose: list[dict[str, Any]] = []
    for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise RetainError(f"invalid JSON on line {line_no}: {exc}") from exc
        if isinstance(obj, dict) and isinstance(obj.get("messages"), list):
            sid = str(obj.get("session_id") or f"line-{line_no}")
            if sid not in sessions:
                sessions[sid] = []
                order.append(sid)
            for m in obj["messages"]:
                if isinstance(m, str):
                    m = {"text": m}
                m = dict(m)
                m.setdefault("session_id", sid)
                if obj.get("ts") and "ts" not in m:
                    m["ts"] = obj["ts"]
                sessions[sid].append(m)
        else:
            if isinstance(obj, str):
                obj = {"text": obj}
            loose.append(obj)

    if preflight and (sessions or loose):
        _preflight_llm(llm, conn)

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    total_facts = 0
    total_summaries = 0
    for sid in order:
        try:
            res = retain(conn, sessions[sid], bank_id=bank_id, embedder=embedder, llm=llm, offline=offline, preflight=False)
        except Exception as exc:  # noqa: BLE001
            if not continue_on_error:
                raise
            errors.append({"session_id": sid, "error": str(exc)})
            continue
        results.append({"session_id": sid, **res})
        total_facts += len(res.get("fact_ids", []))
        total_summaries += len(res.get("summary_ids", []))
    if loose:
        try:
            res = retain(conn, loose, bank_id=bank_id, embedder=embedder, llm=llm, offline=offline, preflight=False)
        except Exception as exc:  # noqa: BLE001
            if not continue_on_error:
                raise
            errors.append({"session_id": None, "error": str(exc)})
        else:
            results.append({"session_id": None, **res})
            total_facts += len(res.get("fact_ids", []))
            total_summaries += len(res.get("summary_ids", []))
    return {
        "sessions": len(results),
        "summaries": total_summaries,
        "facts": total_facts,
        "results": results,
        "errors": errors,
    }
