"""Validate + normalize the LLM extraction JSON (summary/quotes, category, facts, entities, ops)."""
from __future__ import annotations

import re
from typing import Any

from .db import parse_ts
from .util import truncate_words

NETWORKS = ("world", "experience", "opinion", "observation")
OPS = ("add", "update", "merge", "skip")

_OP_ALIASES = {
    "add": "add",
    "create": "add",
    "new": "add",
    "insert": "add",
    "update": "update",
    "replace": "update",
    "supersede": "update",
    "delete": "update",
    "remove": "update",
    "retract": "update",
    "invalidate": "update",
    "merge": "merge",
    "dedupe": "merge",
    "duplicate": "merge",
    "combine": "merge",
    "skip": "skip",
    "noop": "skip",
    "no_op": "skip",
    "no-op": "skip",
    "none": "skip",
    "ignore": "skip",
    "keep": "skip",
}

_TARGET_RE = re.compile(r"^\s*(?:(fact|summary)\s*[:#]?\s*)?(\d+)\s*$", re.IGNORECASE)
_ELLIPSIS_RE = re.compile(r"\s*(?:…|\.\.\.)\s*")


class ExtractionError(ValueError):
    pass


def _clean_str(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def _normalize_ws(text: str) -> str:
    return " ".join(str(text or "").split())


def _strip_quote_edges(text: str) -> str:
    q = str(text or "").strip()
    q = q.strip('"“”\'‘’')
    q = re.sub(r"^(?:\.\.\.|…)+\s*", "", q)
    q = re.sub(r"\s*(?:\.\.\.|…)+$", "", q)
    return q.strip()


def _split_quote_parts(text: str) -> list[str]:
    parts = [_strip_quote_edges(p) for p in _ELLIPSIS_RE.split(str(text or ""))]
    return [p for p in parts if p]


def _find_quote(source_text: str, quote: str) -> str | None:
    """Return the exact source substring matching quote (guarded repair), or None."""
    if not source_text or not quote:
        return None
    q = _strip_quote_edges(quote)
    if not q:
        return None
    if q in source_text:
        return q
    q_norm = _normalize_ws(q)
    if not q_norm:
        return None
    tokens = q_norm.split(" ")
    pattern = r"\s+".join(re.escape(t) for t in tokens)
    m = re.search(pattern, source_text, flags=re.IGNORECASE)
    if m:
        return m.group(0)
    q_trim = q_norm.rstrip(".,;:!?… ")
    if q_trim and q_trim != q_norm:
        tokens = q_trim.split(" ")
        pattern = r"\s+".join(re.escape(t) for t in tokens)
        m = re.search(pattern, source_text, flags=re.IGNORECASE)
        if m:
            return m.group(0)
    return None


def _join_quotes(quotes: list[str], max_words: int) -> str:
    if not quotes:
        return ""
    joined = " … ".join(quotes)
    if len(joined.split()) <= max_words:
        return joined
    kept: list[str] = []
    total = 0
    for q in quotes:
        w = len(q.split())
        if kept and total + w > max_words:
            break
        kept.append(q)
        total += w
        if total >= max_words:
            break
    joined = " … ".join(kept)
    if len(joined.split()) > max_words:
        joined = truncate_words(joined, max_words)
    return joined


def parse_target_id(value: Any) -> str | None:
    """Normalize a target reference to 'fact:12' / 'summary:3' (bare numbers mean facts)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        oid = int(value)
        return f"fact:{oid}" if oid > 0 else None
    s = str(value).strip().lower()
    if not s:
        return None
    m = _TARGET_RE.match(s)
    if not m:
        return None
    kind = (m.group(1) or "fact").lower()
    oid = int(m.group(2))
    if oid <= 0:
        return None
    return f"{kind}:{oid}"


def validate_extraction(
    data: Any,
    categories: list[str],
    max_summary_words: int = 200,
    source_text: str | None = None,
    tz: Any = None,
) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ExtractionError("LLM output is not a JSON object")

    quote_stats = {"provided": 0, "kept": 0, "dropped": 0, "facts_dropped": 0, "facts_unquoted": 0}
    raw_summary = _clean_str(data.get("summary"))
    raw_quotes = data.get("quotes")
    summary_source = "summary"
    summary = ""

    if source_text is not None and raw_quotes is not None:
        items: list[Any]
        if isinstance(raw_quotes, str):
            items = [raw_quotes]
        elif isinstance(raw_quotes, list):
            items = raw_quotes
        else:
            items = []
        valid_quotes: list[str] = []
        seen_quotes: set[str] = set()
        for item in items:
            if not isinstance(item, str):
                continue
            for part in _split_quote_parts(item):
                quote_stats["provided"] += 1
                found = _find_quote(source_text, part)
                if found is None:
                    quote_stats["dropped"] += 1
                    continue
                key = _normalize_ws(found).lower()
                if key in seen_quotes:
                    continue
                seen_quotes.add(key)
                valid_quotes.append(found)
                quote_stats["kept"] += 1
        if valid_quotes:
            summary = _join_quotes(valid_quotes, max_summary_words)
            summary_source = "quotes"
        elif raw_summary:
            summary = truncate_words(raw_summary, max_summary_words)
            summary_source = "summary_fallback"
        else:
            raise ExtractionError("LLM output missing non-empty 'summary' or valid 'quotes'")
    else:
        if not raw_summary:
            raise ExtractionError("LLM output missing non-empty 'summary'")
        summary = truncate_words(raw_summary, max_summary_words)

    cat = (_clean_str(data.get("category")) or "other").lower()
    if cat not in categories:
        cat = "other" if "other" in categories else categories[-1]

    raw_facts = data.get("facts")
    if raw_facts is None:
        raw_facts = []
    if not isinstance(raw_facts, list):
        raise ExtractionError("LLM output 'facts' must be a list")

    facts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw_facts:
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, dict):
            continue
        text = _clean_str(item.get("text"))
        if not text:
            continue
        norm = " ".join(text.lower().split())
        if norm in seen:
            continue
        seen.add(norm)

        quote_raw = _clean_str(item.get("quote"))
        if source_text is not None:
            if quote_raw:
                if _find_quote(source_text, quote_raw) is None:
                    quote_stats["facts_dropped"] += 1
                    continue
            else:
                quote_stats["facts_unquoted"] += 1

        network = (_clean_str(item.get("network")) or "world").lower()
        if network not in NETWORKS:
            network = "world"
        conf = item.get("confidence", 0.6)
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = 0.6
        conf = max(0.0, min(1.0, conf))
        valid_from = item.get("valid_from")
        valid_from_ts = None
        valid_from_invalid = False
        if valid_from not in (None, ""):
            parsed = parse_ts(valid_from, default=0, tz=tz)
            if parsed and parsed > 0:
                valid_from_ts = parsed
            else:
                valid_from_invalid = True
        fact_cat = (_clean_str(item.get("category")) or "").lower()
        if fact_cat not in categories:
            fact_cat = cat

        raw_op = item.get("op", item.get("operation", item.get("action")))
        op_key = str(raw_op).strip().lower() if raw_op is not None else ""
        op = _OP_ALIASES.get(op_key, "add")
        op_explicit = op_key in _OP_ALIASES
        target_id = parse_target_id(item.get("target_id", item.get("target", item.get("targetId"))))
        if op != "add" and target_id is None:
            op = "add"
        if op == "add":
            target_id = None

        facts.append(
            {
                "text": text,
                "subject": _clean_str(item.get("subject")),
                "predicate": _clean_str(item.get("predicate")),
                "object": _clean_str(item.get("object")),
                "network": network,
                "category": fact_cat,
                "valid_from": valid_from_ts,
                "valid_from_invalid": valid_from_invalid,
                "confidence": conf,
                "op": op,
                "op_explicit": op_explicit,
                "target_id": target_id,
            }
        )

    raw_entities = data.get("entities")
    if raw_entities is None:
        raw_entities = []
    entities: list[dict[str, str]] = []
    seen_ent: set[str] = set()
    if isinstance(raw_entities, list):
        for item in raw_entities:
            if isinstance(item, str):
                item = {"name": item}
            if not isinstance(item, dict):
                continue
            name = _clean_str(item.get("name"))
            if not name:
                continue
            key = name.lower()
            if key in seen_ent:
                continue
            seen_ent.add(key)
            entities.append({"name": name, "type": _clean_str(item.get("type")) or "other"})

    return {
        "summary": summary,
        "category": cat,
        "facts": facts,
        "entities": entities,
        "quote_stats": quote_stats,
        "summary_source": summary_source,
    }
