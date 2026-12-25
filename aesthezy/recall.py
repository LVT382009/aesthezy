"""Recall: hybrid BM25 + dense (blink) + time/entity hints + graph 1-hop -> RRF -> bounded occupancy
-> core memory -> category boost -> rerank -> abstention -> token budget -> cited packet."""
from __future__ import annotations

import calendar
import json
import re
import sqlite3
import unicodedata
from datetime import datetime, timezone
from typing import Any

from . import config, db, decide, index, trust
from .embed import get_embedder, get_reranker
from .packet import build_packet, make_citation
from .util import estimate_tokens

_NEG_RE = re.compile(
    r"(?i)\b(not|no|never|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|except|without|không|chưa|đừng|chẳng|trừ)\b"
)

_CATEGORY_HINTS: dict[str, list[str]] = {
    "coding": ["code", "bug", "error", "function", "python", "javascript", "api", "repo", "git", "compile", "test", "debug", "lỗi", "hàm", "lập trình"],
    "preferences": ["prefer", "favorite", "favourite", "like", "love", "hate", "style", "theme", "thích", "ghét", "yêu thích", "sở thích"],
    "project_context": ["project", "aesthezy", "plan", "roadmap", "milestone", "feature", "dự án", "kế hoạch"],
    "personal": ["family", "birthday", "health", "friend", "home", "wife", "husband", "gia đình", "sinh nhật", "sức khỏe"],
    "work": ["job", "meeting", "deadline", "boss", "company", "salary", "công việc", "họp", "công ty"],
    "learning": ["learn", "study", "course", "book", "read", "học", "khóa học", "sách"],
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


def parse_time_hint(query: str, now: int | None = None) -> tuple[int, int] | None:
    now = now or db.now_ts()
    low = (query or "").lower()
    dt = datetime.fromtimestamp(now, tz=timezone.utc)
    day_start = int(calendar.timegm(datetime(dt.year, dt.month, dt.day).timetuple()))
    if re.search(r"\b(yesterday|hôm qua)\b", low):
        return day_start - 86400, day_start
    if re.search(r"\b(today|hôm nay)\b", low):
        return day_start, now + 1
    if re.search(r"\b(last week|tuần trước)\b", low):
        return now - 7 * 86400, now + 1
    if re.search(r"\b(last month|tháng trước)\b", low):
        return now - 30 * 86400, now + 1
    if re.search(r"\b(last year|năm ngoái)\b", low):
        return int(calendar.timegm(datetime(dt.year - 1, 1, 1).timetuple())), int(calendar.timegm(datetime(dt.year, 1, 1).timetuple()))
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
        start = int(calendar.timegm(datetime(y, month, 1).timetuple()))
        if month == 12:
            end = int(calendar.timegm(datetime(y + 1, 1, 1).timetuple()))
        else:
            end = int(calendar.timegm(datetime(y, month + 1, 1).timetuple()))
        return start, end
    if year is not None:
        return int(calendar.timegm(datetime(year, 1, 1).timetuple())), int(calendar.timegm(datetime(year + 1, 1, 1).timetuple()))
    return None


def _speaker(conn: sqlite3.Connection, source_ids: list[int]) -> str | None:
    if not source_ids:
        return None
    row = conn.execute("SELECT actor FROM sources WHERE id=?", (source_ids[0],)).fetchone()
    return row["actor"] if row else None


def _row_to_item(conn: sqlite3.Connection, kind: str, row: sqlite3.Row, score: float, **extra: Any) -> dict[str, Any]:
    source_ids = trust.parse_source_ids(row["source_ids"])
    ts = row["mentioned_at"] if kind == "fact" else row["valid_from"]
    if ts is None:
        ts = row["valid_from"] if kind == "fact" else row["created_at"]
    item = {
        "type": kind,
        "id": int(row["id"]),
        "text": row["text"],
        "category": row["category"],
        "trust": row["trust"],
        "status": row["status"],
        "ts": int(ts) if ts else None,
        "session_id": row["session_id"] if kind == "summary" else None,
        "speaker": _speaker(conn, source_ids),
        "score": float(score),
        "pinned": bool(row["pinned"]) if kind == "fact" else False,
        "source_ids": source_ids,
    }
    item.update(extra)
    item["citation"] = make_citation(item)
    return item


def _decision_meta(info: dict[str, Any] | None, used: bool, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(info, dict):
        return {"used": False}
    return {
        "used": bool(used),
        "model": info.get("model"),
        "decisions": info.get("decisions"),
        "error": info.get("error"),
        "kept_ids": [f"{it['type']}:{it['id']}" for it in evidence] if used else [],
    }


def recall(
    conn: sqlite3.Connection,
    query: str,
    bank_id: str = "default",
    *,
    k: int = 5,
    category: str | None = None,
    as_of: int | None = None,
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
    embedder = embedder or get_embedder()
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
    tau_dense = float(config.get_setting(conn, "abstention.tau_dense", 0.31))
    tau_rerank = float(config.get_setting(conn, "abstention.tau_rerank", 0.53))
    budget = int(token_budget if token_budget is not None else config.get_setting(conn, "recall.token_budget", 6000))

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
    time_range = parse_time_hint(query)

    def _passes(row: sqlite3.Row, kind: str) -> bool:
        if as_of is not None:
            if row["status"] not in ("active", "superseded"):
                return False
            vf = row["valid_from"]
            vt = row["valid_to"]
            inv = row["invalidated_at"] if kind == "fact" else None
            if vf is not None and vf > as_of:
                return False
            if vt is not None and vt <= as_of:
                return False
            if inv is not None and inv <= as_of:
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
    if use_rerank and reranker is not None and kept and not has_negation(query) and not lexical_only:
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
                relevant = [
                    it
                    for it in decision_pool
                    if decisions.get(f"{it['type']}:{it['id']}", {}).get("relevant") is True
                ]
                evidence = relevant[: max(1, k)]
                decision_used = True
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
            packet["decision"] = _decision_meta(decision_info, decision_used, evidence)
        return packet

    core_items: list[dict[str, Any]] = []
    if use_core:
        core_tokens = 0
        for row in conn.execute(
            "SELECT * FROM facts WHERE bank_id=? AND pinned=1 AND trust='trusted' AND status='active' ORDER BY id LIMIT ?",
            (bank_id, max_core),
        ):
            item = _row_to_item(conn, "fact", row, 1.0, core=True)
            cost = estimate_tokens(item["text"]) + 20
            if core_items and core_tokens + cost > 500:
                break
            core_items.append(item)
            core_tokens += cost
        core_ids = {it["id"] for it in core_items}
        evidence = [it for it in evidence if not (it["type"] == "fact" and it["id"] in core_ids)]

    packed: list[dict[str, Any]] = []
    used = 0
    for item in core_items + evidence:
        cost = estimate_tokens(item["text"]) + 20
        if packed and used + cost > budget:
            break
        packed.append(item)
        used += cost

    now = db.now_ts()
    with conn:
        for item in packed:
            if item.get("core") or item["type"] != "fact":
                continue
            conn.execute(
                "UPDATE facts SET access_count = access_count + 1, last_accessed_at = ? WHERE id = ?",
                (now, item["id"]),
            )

    packet = build_packet(query, packed, abstain=False, token_budget=budget, categories=categories)
    if decision_info is not None:
        packet["decision"] = _decision_meta(decision_info, decision_used, evidence)
    return packet


def pin(conn: sqlite3.Connection, fact_id: int, pinned: bool = True) -> dict[str, Any]:
    row = conn.execute("SELECT id, trust, status FROM facts WHERE id=?", (fact_id,)).fetchone()
    if row is None:
        raise ValueError(f"fact {fact_id} not found")
    with conn:
        conn.execute("UPDATE facts SET pinned=?, updated_at=? WHERE id=?", (1 if pinned else 0, db.now_ts(), fact_id))
        db.audit(conn, "pin" if pinned else "unpin", actor="user", target_type="fact", target_id=fact_id)
    return {"id": fact_id, "pinned": bool(pinned), "trust": row["trust"], "status": row["status"]}
