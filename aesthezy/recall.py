"""Recall: hybrid BM25 + dense (blink) + time/entity hints + graph 1-hop -> RRF -> bounded occupancy
-> core memory -> category boost -> rerank -> abstention -> token budget -> cited packet."""
from __future__ import annotations

import calendar
import json
import re
import sqlite3
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any

from . import config, db, decide, index, trust
from .embed import get_embedder, get_reranker
from .packet import PACKET_HEADER, build_packet, item_token_cost, make_citation
from .util import estimate_tokens, truncate_to_tokens

_NEG_RE = re.compile(
    r"(?i)\b(not|no|never|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|except|without|không|chưa|đừng|chẳng|trừ)\b"
)

_BROAD_QUERY_RE = re.compile(
    r"(?i)\b(how many|how much|how long|how often|how old|what time|when did|order|first|before|after|"
    r"earliest|latest|total|all|list|between|days? passed|what are the|which two|which three|both|"
    r"different|various|each|every)\b"
)


def _needs_broad_evidence(query: str) -> bool:
    return bool(_BROAD_QUERY_RE.search(query or ""))

_CATEGORY_HINTS: dict[str, list[str]] = {
    "coding": [
        "code", "coding", "coded", "bug", "bugs", "error", "errors", "function", "functions",
        "python", "javascript", "api", "apis", "repo", "repos", "git", "compile", "compiling",
        "test", "tests", "testing", "debug", "debugging", "lỗi", "hàm", "lập trình",
    ],
    "project_context": [
        "project", "projects", "aesthezy", "plan", "plans", "planning", "roadmap", "roadmaps",
        "milestone", "milestones", "feature", "features", "dự án", "kế hoạch",
    ],
    "work": [
        "job", "jobs", "meeting", "meetings", "deadline", "deadlines", "boss", "company",
        "salary", "công việc", "họp", "công ty",
    ],
    "personal": [
        "family", "birthday", "birthdays", "health", "friend", "friends", "home", "wife",
        "husband", "gia đình", "sinh nhật", "sức khỏe",
    ],
    "learning": [
        "learn", "learning", "study", "studying", "course", "courses", "book", "books",
        "read", "reading", "học", "khóa học", "sách",
    ],
    "preferences": [
        "prefer", "prefers", "preferred", "preference", "preferences", "favorite", "favourite",
        "favorites", "favourites", "like", "likes", "liked", "love", "loves", "loved",
        "hate", "hates", "hated", "style", "styles", "theme", "themes",
        "thích", "ghét", "yêu thích", "sở thích",
    ],
}

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9,
    "sep": 9, "sept": 9, "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}


def has_negation(query: str) -> bool:
    return bool(_NEG_RE.search(query or ""))


_VI_UNACCENTED = {
    "du", "an", "nguoi", "dung", "gi", "nao", "cua", "va", "dang", "hoc", "song", "tai", "lam",
    "viec", "thich", "khong", "cong", "nghe", "tep", "chinh", "thanh", "pho", "do", "uong",
    "yeu", "bang", "cu", "vai", "tro", "han", "chot", "lich", "danh", "gia", "cot", "moc",
    "phu", "trach", "bao", "nhieu", "khi", "la", "o", "cac", "mot", "nhung",
}


def is_unaccented_vietnamese(query: str) -> bool:
    """Detect Vietnamese typed without diacritics (blink + mMARCO are weak on it; BM25 is strong)."""
    q = query or ""
    if any(ch in "đĐ" for ch in q):
        return False
    if any(unicodedata.category(ch) == "Mn" for ch in unicodedata.normalize("NFD", q)):
        return False
    words = set(re.findall(r"[a-z]+", q.lower()))
    return len(words & _VI_UNACCENTED) >= 2


def normalize_query_for_rerank(query: str) -> str:
    """Rewrite first-person questions to third-person so the cross-encoder matches stored facts."""
    s = query or ""
    s = re.sub(r"\bI'm\b", "the user is", s, flags=re.I)
    s = re.sub(r"\bI am\b", "the user is", s, flags=re.I)
    s = re.sub(r"\bI've\b", "the user has", s, flags=re.I)
    s = re.sub(r"\bI\b", "the user", s)
    s = re.sub(r"\bmy\b", "the user's", s, flags=re.I)
    s = re.sub(r"\bme\b", "the user", s, flags=re.I)
    s = re.sub(r"\bmine\b", "the user's", s, flags=re.I)
    s = re.sub(r"\bdo the user\b", "does the user", s, flags=re.I)
    s = re.sub(r"\bTôi\b", "Người dùng", s)
    s = re.sub(r"\btôi\b", "người dùng", s)
    s = re.sub(r"\bmình\b", "người dùng", s)
    return s


def guess_category(query: str, categories: list[str]) -> str | None:
    low = (query or "").lower()
    for cat, words in _CATEGORY_HINTS.items():
        if cat not in categories:
            continue
        for w in words:
            if re.search(r"(?i)(?<!\w)" + re.escape(w) + r"(?!\w)", low):
                return cat
    return None


def build_fts_query(query: str) -> str:
    tokens = re.findall(r"[\w]+", query or "", flags=re.UNICODE)
    tokens = [t for t in tokens if len(t) >= 1][:24]
    if not tokens:
        return ""
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)


_WORD_NUMBERS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "couple": 2,
    "few": 3,
    "several": 3,
}
_UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
_WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


def _parse_count(token: str) -> int | None:
    token = (token or "").strip().lower()
    if token.isdigit():
        return int(token)
    return _WORD_NUMBERS.get(token)


def parse_time_hint(query: str, now: int | None = None, tz: Any = None) -> tuple[int, int] | None:
    if now is None:
        now = db.now_ts()
    low = (query or "").lower()
    zone = db._coerce_tz(tz)
    dt = db._to_local(now, zone)
    day_start = db.day_start(now, zone)
    day_end = db.day_end(now, zone)

    def _local(y: int, m: int, d: int) -> int:
        return int((datetime(y, m, d, tzinfo=zone) - db._EPOCH).total_seconds())

    num_pat = r"(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|couple|few|several)"
    m = re.search(rf"\b{num_pat}\s+(day|week|month|year)s?\s+ago\b", low)
    if m:
        n = _parse_count(m.group(1))
        unit = _UNIT_DAYS.get(m.group(2), 1)
        if n is not None:
            center = now - n * unit * 86400
            return center - unit * 86400, center + unit * 86400
    m = re.search(rf"\b(?:past|last|in the past|over the past)\s+{num_pat}\s+(day|week|month|year)s?\b", low)
    if m:
        n = _parse_count(m.group(1))
        unit = _UNIT_DAYS.get(m.group(2), 1)
        if n is not None:
            return now - n * unit * 86400, day_end
    m = re.search(r"\b(?:last|on)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", low)
    if m:
        target = _WEEKDAYS[m.group(1)]
        days_back = (dt.weekday() - target) % 7
        if days_back == 0:
            days_back = 7
        start_dt = datetime(dt.year, dt.month, dt.day, tzinfo=zone) - timedelta(days=days_back)
        start = int((start_dt - db._EPOCH).total_seconds())
        return start, db.day_end(start, zone)
    if re.search(r"\b(yesterday|hôm qua)\b", low):
        return db.day_start(day_start - 1, zone), day_start
    if re.search(r"\b(today|hôm nay)\b", low):
        return day_start, day_end
    if re.search(r"\b(last week|tuần trước)\b", low):
        return now - 7 * 86400, day_end
    if re.search(r"\b(last month|past month|tháng trước)\b", low):
        return now - 30 * 86400, day_end
    if re.search(r"\b(last year|năm ngoái)\b", low):
        return _local(dt.year - 1, 1, 1), _local(dt.year, 1, 1)
    if re.search(r"\b(past year|last 12 months)\b", low):
        return now - 365 * 86400, day_end
    m = re.search(r"\b(19|20)\d{2}\b", low)
    year = None
    if m:
        year = int(m.group(0))
    month = None
    for name, num in _MONTHS.items():
        if re.search(r"(?<!\w)" + name + r"(?!\w)", low):
            month = num
            break
    if month is None:
        vm = re.search(r"tháng\s+(\d{1,2})", low)
        if vm and 1 <= int(vm.group(1)) <= 12:
            month = int(vm.group(1))
    if month is not None:
        y = year or dt.year
        start = _local(y, month, 1)
        if month == 12:
            end = _local(y + 1, 1, 1)
        else:
            end = _local(y, month + 1, 1)
        return start, end
    if year is not None:
        return _local(year, 1, 1), _local(year + 1, 1, 1)
    return None


def _speaker_from_text(text: str) -> str | None:
    t = str(text or "").strip()
    if re.match(r"(?i)^the\s+assistant\b|^assistant\b", t):
        return "assistant"
    if re.match(r"(?i)^the\s+user\b|^user\b", t):
        return "user"
    return None


def _source_actors(conn: sqlite3.Connection, source_ids: list[int]) -> str:
    actors: list[str] = []
    for sid in source_ids:
        row = conn.execute("SELECT actor FROM sources WHERE id=?", (sid,)).fetchone()
        if row is not None and row["actor"] not in (None, ""):
            actors.append(str(row["actor"]))
    if not actors:
        return "-"
    unique = set(actors)
    return actors[0] if len(unique) == 1 else "mixed"


def _source_sessions(conn: sqlite3.Connection, source_ids: list[int]) -> str:
    sessions: list[str] = []
    for sid in source_ids:
        row = conn.execute("SELECT session_id FROM sources WHERE id=?", (sid,)).fetchone()
        if row is not None and row["session_id"] not in (None, ""):
            sessions.append(str(row["session_id"]))
    if not sessions:
        return "-"
    unique = set(sessions)
    return sessions[0] if len(unique) == 1 else "multiple"


def _row_to_item(conn: sqlite3.Connection, kind: str, row: sqlite3.Row, score: float, **extra: Any) -> dict[str, Any]:
    source_ids = trust.parse_source_ids(row["source_ids"])
    ts = row["mentioned_at"] if kind == "fact" else row["valid_from"]
    if ts is None:
        ts = row["valid_from"] if kind == "fact" else row["created_at"]
    speaker = _speaker_from_text(row["text"])
    if speaker is None and kind == "fact":
        subject = str(row["subject"] or "").strip().lower()
        if subject in {"user", "the user"}:
            speaker = "user"
        elif subject in {"assistant", "the assistant"}:
            speaker = "assistant"
    if speaker is None:
        speaker = _source_actors(conn, source_ids)
    if kind == "summary":
        session_id = row["session_id"] or "-"
    else:
        session_id = _source_sessions(conn, source_ids)
    item = {
        "type": kind,
        "id": int(row["id"]),
        "text": row["text"],
        "category": row["category"],
        "trust": row["trust"],
        "status": row["status"],
        "ts": int(ts) if ts else None,
        "session_id": session_id,
        "speaker": speaker,
        "score": float(score),
        "pinned": bool(row["pinned"]) if kind == "fact" else False,
        "source_ids": source_ids,
    }
    item.update(extra)
    item["citation"] = make_citation(item)
    return item


def _decision_meta(
    info: dict[str, Any] | None,
    used: bool,
    evidence: list[dict[str, Any]],
    *,
    primary_ids: list[str] | None = None,
    supporting_ids: list[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(info, dict):
        return {"used": False}
    return {
        "used": bool(used),
        "model": info.get("model"),
        "format": info.get("format"),
        "decisions": info.get("decisions"),
        "error": info.get("error"),
        "kept_ids": [f"{it['type']}:{it['id']}" for it in evidence] if used else [],
        "primary_ids": list(primary_ids or []) if used else [],
        "supporting_ids": list(supporting_ids or []) if used else [],
    }


def recall(
    conn: sqlite3.Connection,
    query: str,
    bank_id: str = "default",
    *,
    k: int = 5,
    category: str | None = None,
    as_of: int | None = None,
    now: int | None = None,
    include_quarantined: bool = False,
    use_core: bool = True,
    use_rerank: bool = True,
    token_budget: int | None = None,
    offline: bool | None = None,
    embedder: Any = None,
    reranker: Any = "auto",
    decision_client: Any = None,
    use_decision: bool | None = None,
    abstain_gate: bool = True,
) -> dict[str, Any]:
    query = (query or "").strip()
    if not query:
        raise ValueError("query must be non-empty")
    pref = decide.is_preference_query(query)
    temporal = (not pref) and decide.is_temporal_query(query)
    comparison = (not pref) and decide.is_comparison_query(query)
    broad = _needs_broad_evidence(query)
    embedder = embedder or get_embedder(conn)
    index.ensure_model(conn, str(embedder.model_id))
    categories = config.get_categories(conn)
    wd = float(config.get_setting(conn, "recall.rrf_dense_weight", 0.8))
    lexical_only = is_unaccented_vietnamese(query)
    if lexical_only:
        wd = 0.35
    rrf_k = int(config.get_setting(conn, "recall.rrf_k", 10))
    max_untrusted = int(config.get_setting(conn, "recall.max_untrusted", 2))
    max_core = int(config.get_setting(conn, "recall.max_core_items", 10))
    cat_boost = float(config.get_setting(conn, "recall.category_boost", 0.05))
    rerank_pool = int(config.get_setting(conn, "recall.rerank_pool", 20))
    rerank_keep = int(config.get_setting(conn, "recall.rerank_keep", 5))
    if broad:
        rerank_pool = max(rerank_pool, 30)
        rerank_keep = max(rerank_keep, 10)
        k = max(k, 10)
    tau_dense = float(config.get_setting(conn, "abstention.tau_dense", 0.31))
    tau_rerank = float(config.get_setting(conn, "abstention.tau_rerank", 0.53))
    budget = int(token_budget if token_budget is not None else config.get_setting(conn, "recall.token_budget", 6000))

    if hasattr(embedder, "encode_query"):
        qvec = embedder.encode_query([query])[0]
    else:
        qvec = embedder.encode([query])[0]
    candidates: dict[tuple[str, int], dict[str, Any]] = {}

    for rank, (fid, dist) in enumerate(index.search_facts(conn, bank_id, qvec, k=50), 1):
        candidates.setdefault(("fact", fid), {})["dense_rank"] = rank
        candidates[("fact", fid)]["dense_dist"] = dist
    for rank, (sid, dist) in enumerate(index.search_summaries(conn, bank_id, qvec, k=50), 1):
        candidates.setdefault(("summary", sid), {})["dense_rank"] = rank
        candidates[("summary", sid)]["dense_dist"] = dist

    fts_q = build_fts_query(query)
    if fts_q:
        try:
            for rank, row in enumerate(
                conn.execute(
                    "SELECT f.id, bm25(fts_facts) AS s FROM fts_facts JOIN facts f ON f.id = fts_facts.rowid "
                    "WHERE fts_facts MATCH ? AND f.bank_id = ? AND f.status = 'active' ORDER BY s LIMIT 50",
                    (fts_q, bank_id),
                ),
                1,
            ):
                candidates.setdefault(("fact", int(row["id"])), {})["bm25_rank"] = rank
            for rank, row in enumerate(
                conn.execute(
                    "SELECT s.id, bm25(fts_summaries) AS s FROM fts_summaries JOIN summaries s ON s.id = fts_summaries.rowid "
                    "WHERE fts_summaries MATCH ? AND s.bank_id = ? AND s.status = 'active' ORDER BY s LIMIT 50",
                    (fts_q, bank_id),
                ),
                1,
            ):
                candidates.setdefault(("summary", int(row["id"])), {})["bm25_rank"] = rank
        except sqlite3.OperationalError:
            pass

    guessed = guess_category(query, categories)
    time_range = parse_time_hint(query, now=now, tz=config.get_timezone(conn))

    def _passes(row: sqlite3.Row, kind: str) -> bool:
        if as_of is not None:
            if row["status"] not in ("active", "superseded"):
                return False
            vf = row["valid_from"]
            if vf is not None and vf > as_of:
                return False
            if kind == "fact":
                mentioned = row["mentioned_at"]
                if mentioned is not None and mentioned > as_of:
                    return False
                vt = row["valid_to"]
                if vt is not None and vt <= as_of:
                    return False
                inv = row["invalidated_at"]
                if inv is not None and inv <= as_of:
                    return False
            else:
                vt = row["valid_to"]
                if row["status"] == "superseded" and vt is not None and vt <= as_of:
                    return False
        else:
            if row["status"] != "active":
                return False
        if not include_quarantined and (row["trust"] == "quarantined" or row["status"] == "quarantined"):
            return False
        if category and row["category"] != category:
            return False
        return True

    items: list[dict[str, Any]] = []
    for (kind, oid), meta in candidates.items():
        table = "facts" if kind == "fact" else "summaries"
        row = conn.execute(f"SELECT * FROM {table} WHERE id=? AND bank_id=?", (oid, bank_id)).fetchone()
        if row is None or not _passes(row, kind):
            continue
        score = 0.0
        if "dense_rank" in meta:
            score += wd / (rrf_k + meta["dense_rank"])
        if "bm25_rank" in meta:
            score += (1.0 - wd) / (rrf_k + meta["bm25_rank"])
        if guessed and row["category"] == guessed:
            score += cat_boost
        item = _row_to_item(
            conn,
            kind,
            row,
            score,
            dense_dist=meta.get("dense_dist"),
            dense_rank=meta.get("dense_rank"),
            bm25_rank=meta.get("bm25_rank"),
            rrf_score=score,
        )
        items.append(item)

    # Entity hints: boost facts linked to entities mentioned in the query.
    qlow = query.lower()
    entity_ids: list[int] = []
    for r in conn.execute("SELECT id, name, canonical_name, aliases FROM entities WHERE bank_id=?", (bank_id,)):
        names = [r["name"], r["canonical_name"]]
        try:
            names.extend(json.loads(r["aliases"] or "[]"))
        except ValueError:
            pass
        if any(n and str(n).lower() in qlow for n in names):
            entity_ids.append(int(r["id"]))
    if entity_ids:
        placeholders = ",".join("?" for _ in entity_ids)
        linked = {
            int(r[0])
            for r in conn.execute(
                f"SELECT DISTINCT fact_id FROM fact_entities WHERE entity_id IN ({placeholders})", entity_ids
            )
        }
        for it in items:
            if it["type"] == "fact" and it["id"] in linked:
                it["score"] += 0.02
                it["rrf_score"] = it["score"]
                it["entity_hint"] = True

    # Graph 1-hop expansion from top hits (temporal/semantic/entity/causal edges).
    items.sort(key=lambda x: x["score"], reverse=True)
    existing = {(it["type"], it["id"]) for it in items}
    for parent in items[:5]:
        if parent["type"] != "fact":
            continue
        for e in conn.execute(
            "SELECT src_fact_id, dst_fact_id, kind FROM edges WHERE bank_id=? AND (src_fact_id=? OR dst_fact_id=?)",
            (bank_id, parent["id"], parent["id"]),
        ):
            nb = int(e["dst_fact_id"]) if int(e["src_fact_id"]) == parent["id"] else int(e["src_fact_id"])
            if ("fact", nb) in existing:
                continue
            row = conn.execute("SELECT * FROM facts WHERE id=? AND bank_id=?", (nb, bank_id)).fetchone()
            if row is None or not _passes(row, "fact"):
                continue
            item = _row_to_item(conn, "fact", row, parent["score"] * 0.5, graph_from=parent["id"], graph_kind=e["kind"])
            items.append(item)
            existing.add(("fact", nb))

    if time_range is not None and items:
        start, end = time_range
        in_range = [it for it in items if it["ts"] is not None and start <= it["ts"] < end]
        if in_range:
            items = in_range

    items.sort(key=lambda x: x["score"], reverse=True)
    if items:
        top = items[0]["score"]
        if top > 0:
            group = [x for x in items if x["score"] >= top * 0.95]
            rest = [x for x in items if x["score"] < top * 0.95]
            group.sort(key=lambda x: x["ts"] or 0, reverse=True)
            items = group + rest

    kept: list[dict[str, Any]] = []
    untrusted_count = 0
    for it in items:
        if it["trust"] == "untrusted":
            if untrusted_count >= max_untrusted:
                continue
            untrusted_count += 1
        kept.append(it)

    if reranker == "auto":
        reranker = get_reranker()
    reranked = False
    evidence: list[dict[str, Any]]
    if use_rerank and reranker is not None and kept and not has_negation(query) and not lexical_only and not pref:
        pool = kept[:rerank_pool]
        try:
            scores = reranker.score(normalize_query_for_rerank(query), [p["text"] for p in pool])
            for p, s in zip(pool, scores):
                p["rerank_score"] = float(s)
                p["score"] = float(s)
            pool.sort(key=lambda x: x["rerank_score"], reverse=True)
            evidence = pool[:rerank_keep]
            reranked = True
        except Exception:
            evidence = kept[:k]
    else:
        evidence = kept[:k]

    # Decision model: yes/no relevance judge over retrieved candidates.
    decision_cfg = config.resolve_decision_config(conn, offline=offline)
    decision_enabled = bool(decision_cfg.get("enabled")) if use_decision is None else bool(use_decision)
    if decision_client is not None:
        decision_enabled = True
    if not abstain_gate:
        decision_enabled = False
    decision_info: dict[str, Any] | None = None
    decision_used = False
    decision_primary_ids: list[str] = []
    decision_supporting_ids: list[str] = []
    if decision_enabled and kept:
        max_candidates = int(decision_cfg.get("max_candidates", 8) or 8)
        decision_pool = pool[:max_candidates] if reranked else kept[:max_candidates]
        try:
            decision_info = decide.decide_candidates(
                conn,
                query,
                decision_pool,
                client=decision_client,
                cfg=decision_cfg,
                offline=offline,
            )
            decisions = decision_info.get("decisions") if isinstance(decision_info, dict) else None
            if decision_info.get("used") and isinstance(decisions, dict) and decisions:
                typesafe = decision_info.get("format") == "typesafe"
                min_conf = decision_cfg.get("min_confidence", 0.0)
                min_conf = 0.0 if min_conf is None else float(min_conf)
                supporting_floor = decision_cfg.get("supporting_floor", 0.05)
                supporting_floor = 0.05 if supporting_floor is None else float(supporting_floor)
                supporting_rerank_floor = decision_cfg.get("supporting_rerank_floor", 0.25)
                supporting_rerank_floor = 0.25 if supporting_rerank_floor is None else float(supporting_rerank_floor)
                pref_threshold = decision_cfg.get("preference_threshold", 0.05)
                pref_threshold = 0.05 if pref_threshold is None else float(pref_threshold)
                primary: list[dict[str, Any]] = []
                for it in decision_pool:
                    d = decisions.get(f"{it['type']}:{it['id']}", {})
                    if d.get("relevant") is not True:
                        continue
                    conf = d.get("confidence")
                    if min_conf > 0 and conf is not None and float(conf) < min_conf:
                        continue
                    primary.append(it)
                supporting: list[dict[str, Any]] = []
                if typesafe and primary and not pref and (temporal or comparison or broad):
                    primary_keys = {(it["type"], it["id"]) for it in primary}
                    for it in decision_pool:
                        if (it["type"], it["id"]) in primary_keys:
                            continue
                        d = decisions.get(f"{it['type']}:{it['id']}", {})
                        conf = d.get("confidence")
                        if conf is None:
                            continue
                        conf = float(conf)
                        if min_conf > 0 and conf < min_conf:
                            continue
                        if conf < supporting_floor:
                            continue
                        rs = it.get("rerank_score")
                        if rs is None or float(rs) < supporting_rerank_floor:
                            continue
                        supporting.append(it)
                    supporting.sort(
                        key=lambda it: (
                            float(decisions.get(f"{it['type']}:{it['id']}", {}).get("confidence") or 0.0),
                            float(it.get("rerank_score") or 0.0),
                        ),
                        reverse=True,
                    )
                max_evidence_cfg = int(config.get_setting(conn, "recall.max_evidence", 0) or 0)
                max_evidence = max_evidence_cfg if max_evidence_cfg > 0 else max(k, rerank_keep)
                evidence = (primary + supporting)[: max(1, max_evidence)]
                decision_used = True
                decision_primary_ids = [f"{it['type']}:{it['id']}" for it in primary]
                decision_supporting_ids = [f"{it['type']}:{it['id']}" for it in supporting]
        except Exception as exc:  # noqa: BLE001
            decision_info = {"used": False, "error": str(exc)[:300]}

    # Abstention gate (2 tiers; decision model overrides thresholds when used).
    abstain = False
    reason = None
    if not abstain_gate:
        pass
    elif decision_used:
        if not evidence:
            abstain = True
            reason = "decision model rejected all candidates"
    elif not evidence:
        abstain = True
        reason = "no matching memory"
    else:
        if reranked:
            top_score = float(evidence[0].get("rerank_score", 0.0))
            tau = tau_rerank
        else:
            dense_scores = [1.0 - it["dense_dist"] for it in evidence if it.get("dense_dist") is not None]
            top_score = max(dense_scores) if dense_scores else 1.0
            tau = tau_dense
        if lexical_only and any(it.get("bm25_rank") == 1 for it in evidence):
            top_score = max(top_score, 1.0)
        if top_score < tau:
            abstain = True
            reason = f"top score {top_score:.3f} below threshold {tau:.2f}"

    if abstain:
        packet = build_packet(query, [], abstain=True, reason=reason, token_budget=budget, categories=categories)
        if decision_info is not None:
            packet["decision"] = _decision_meta(
                decision_info,
                decision_used,
                evidence,
                primary_ids=decision_primary_ids,
                supporting_ids=decision_supporting_ids,
            )
        return packet

    core_items: list[dict[str, Any]] = []
    if use_core:
        core_tokens = 0
        for row in conn.execute(
            "SELECT * FROM facts WHERE bank_id=? AND pinned=1 AND trust='trusted' AND status='active' ORDER BY id LIMIT ?",
            (bank_id, max_core),
        ):
            item = _row_to_item(conn, "fact", row, 1.0, core=True)
            cost = item_token_cost(item)
            if core_items and core_tokens + cost > 500:
                break
            core_items.append(item)
            core_tokens += cost
        core_ids = {it["id"] for it in core_items}
        evidence = [it for it in evidence if not (it["type"] == "fact" and it["id"] in core_ids)]

    budget = max(0, int(budget))
    header_tokens = estimate_tokens(PACKET_HEADER)
    used = header_tokens
    packed: list[dict[str, Any]] = []
    for item in core_items + evidence:
        cost = item_token_cost(item)
        if used + cost <= budget:
            packed.append(item)
            used += cost
            continue
        if not packed and budget > 0:
            prefix = "[core] " if item.get("core") else ""
            remaining = max(
                0,
                budget - used - estimate_tokens(prefix + str(item.get("citation") or "")) - 4,
            )
            marker = "…[truncated]"
            marker_tokens = estimate_tokens(marker)
            if remaining <= marker_tokens:
                new_text = marker
            else:
                new_text = truncate_to_tokens(str(item.get("text") or ""), remaining - marker_tokens).rstrip() + marker
            new_item = dict(item)
            new_item["text"] = new_text
            new_item["truncated"] = True
            packed.append(new_item)
            used += item_token_cost(new_item)

    access_now = db.now_ts()
    try:
        with conn:
            for item in packed:
                if item.get("core") or item["type"] != "fact":
                    continue
                conn.execute(
                    "UPDATE facts SET access_count = access_count + 1, last_accessed_at = ? WHERE id = ?",
                    (access_now, item["id"]),
                )
    except sqlite3.OperationalError:
        pass

    packet = build_packet(query, packed, abstain=False, token_budget=budget, categories=categories)
    if decision_info is not None:
        packet["decision"] = _decision_meta(
            decision_info,
            decision_used,
            evidence,
            primary_ids=decision_primary_ids,
            supporting_ids=decision_supporting_ids,
        )
    return packet


def pin(conn: sqlite3.Connection, fact_id: int, pinned: bool = True) -> dict[str, Any]:
    row = conn.execute("SELECT id, trust, status FROM facts WHERE id=?", (fact_id,)).fetchone()
    if row is None:
        raise ValueError(f"fact {fact_id} not found")
    with conn:
        conn.execute("UPDATE facts SET pinned=?, updated_at=? WHERE id=?", (1 if pinned else 0, db.now_ts(), fact_id))
        db.audit(conn, "pin" if pinned else "unpin", actor="user", target_type="fact", target_id=fact_id)
    return {"id": fact_id, "pinned": bool(pinned), "trust": row["trust"], "status": row["status"]}
