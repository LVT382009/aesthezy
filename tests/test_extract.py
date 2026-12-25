from __future__ import annotations

import pytest

from aesthezy.extract import ExtractionError, validate_extraction

CATS = ["coding", "preferences", "project_context", "personal", "work", "learning", "other"]


def test_valid_extraction():
    data = {
        "summary": "User prefers dark mode.",
        "category": "preferences",
        "facts": [
            {"text": "User prefers dark mode.", "subject": "user", "predicate": "prefers", "object": "dark mode", "network": "opinion", "confidence": 0.9},
            {"text": "ERR_42 happened in retain.py on 2026-12-24.", "network": "experience", "valid_from": "2026-12-24", "confidence": 0.8},
        ],
        "entities": [{"name": "Python", "type": "tool"}, {"name": "Python", "type": "tool"}],
    }
    out = validate_extraction(data, CATS)
    assert out["summary"] == "User prefers dark mode."
    assert out["category"] == "preferences"
    assert len(out["facts"]) == 2
    assert out["facts"][1]["valid_from"] is not None
    assert len(out["entities"]) == 1


def test_missing_summary_raises():
    with pytest.raises(ExtractionError):
        validate_extraction({"facts": []}, CATS)
    with pytest.raises(ExtractionError):
        validate_extraction("not a dict", CATS)


def test_summary_truncated_to_200_words():
    data = {"summary": " ".join(["word"] * 260), "category": "other", "facts": []}
    out = validate_extraction(data, CATS)
    assert len(out["summary"].split()) == 200


def test_unknown_category_falls_back_to_other():
    out = validate_extraction({"summary": "x", "category": "nonsense", "facts": []}, CATS)
    assert out["category"] == "other"


def test_fact_normalization_and_dedupe():
    data = {
        "summary": "x",
        "category": "coding",
        "facts": [
            {"text": "ERR_42 in retain.py", "network": "weird", "confidence": 5},
            {"text": "ERR_42 in retain.py", "network": "world"},
            "plain string fact",
            {"text": ""},
            {"no_text": True},
        ],
    }
    out = validate_extraction(data, CATS)
    assert len(out["facts"]) == 2
    assert out["facts"][0]["network"] == "world"
    assert out["facts"][0]["confidence"] == 1.0
    assert out["facts"][0]["category"] == "coding"
    assert out["facts"][1]["text"] == "plain string fact"


def test_facts_must_be_list():
    with pytest.raises(ExtractionError):
        validate_extraction({"summary": "x", "facts": "nope"}, CATS)


def test_op_and_target_parsing():
    data = {
        "summary": "x",
        "category": "preferences",
        "facts": [
            {"text": "a", "op": "update", "target_id": "fact:12"},
            {"text": "b", "op": "delete", "target_id": 12},
            {"text": "c", "op": "noop", "target_id": "fact:3"},
            {"text": "d", "op": "merge", "target_id": "summary:2"},
            {"text": "e", "op": "merge"},
            {"text": "f", "op": "weird", "target_id": "fact:4"},
            {"text": "g", "target_id": "fact:5"},
        ],
    }
    out = validate_extraction(data, CATS)
    by_text = {f["text"]: f for f in out["facts"]}
    assert by_text["a"]["op"] == "update" and by_text["a"]["target_id"] == "fact:12"
    assert by_text["b"]["op"] == "update" and by_text["b"]["target_id"] == "fact:12"
    assert by_text["c"]["op"] == "skip" and by_text["c"]["target_id"] == "fact:3"
    assert by_text["d"]["op"] == "merge" and by_text["d"]["target_id"] == "summary:2"
    assert by_text["e"]["op"] == "add" and by_text["e"]["target_id"] is None
    assert by_text["f"]["op"] == "add" and by_text["f"]["target_id"] is None
    assert by_text["g"]["op"] == "add" and by_text["g"]["target_id"] is None


def test_op_explicit_flag():
    data = {
        "summary": "x",
        "category": "other",
        "facts": [
            {"text": "explicit", "op": "add"},
            {"text": "implicit"},
        ],
    }
    out = validate_extraction(data, CATS)
    by_text = {f["text"]: f for f in out["facts"]}
    assert by_text["explicit"]["op_explicit"] is True
    assert by_text["implicit"]["op_explicit"] is False
    assert by_text["implicit"]["op"] == "add"


def test_quotes_build_summary_from_exact_spans():
    source = "Hello! I moved to Saigon on 2026-12-18. Still love dark mode. I use Python 3.12."
    data = {
        "summary": "The model tried to rewrite this.",
        "quotes": ["I moved to Saigon on 2026-12-18.", "Still love dark mode.", "I use Python 3.12."],
        "category": "personal",
        "facts": [],
    }
    out = validate_extraction(data, CATS, source_text=source)
    assert out["summary"] == "I moved to Saigon on 2026-12-18. … Still love dark mode. … I use Python 3.12."
    assert out["summary_source"] == "quotes"
    assert out["quote_stats"]["provided"] == 3
    assert out["quote_stats"]["kept"] == 3
    assert out["quote_stats"]["dropped"] == 0


def test_quote_repair_case_and_whitespace_returns_source_substring():
    source = "I moved to Saigon on 2026-12-18."
    data = {
        "summary": "ignored",
        "quotes": ["i moved to   saigon on 2026-12-18"],
        "category": "personal",
        "facts": [],
    }
    out = validate_extraction(data, CATS, source_text=source)
    assert out["summary"] == "I moved to Saigon on 2026-12-18"
    assert out["summary"] in source
    assert out["summary_source"] == "quotes"


def test_invalid_quotes_fall_back_to_summary():
    source = "I prefer dark mode."
    data = {
        "summary": "Fallback summary.",
        "quotes": ["This sentence is not in the source."],
        "category": "preferences",
        "facts": [],
    }
    out = validate_extraction(data, CATS, source_text=source)
    assert out["summary"] == "Fallback summary."
    assert out["summary_source"] == "summary_fallback"
    assert out["quote_stats"]["dropped"] == 1
    assert out["quote_stats"]["kept"] == 0


def test_fact_quote_grounding_drops_invalid_quote():
    source = "I prefer dark mode. I live in Hanoi."
    data = {
        "summary": "ignored",
        "quotes": ["I prefer dark mode."],
        "category": "preferences",
        "facts": [
            {"text": "User prefers dark mode.", "quote": "I prefer dark mode."},
            {"text": "User loves light mode.", "quote": "I love light mode."},
            {"text": "User lives in Hanoi."},
        ],
    }
    out = validate_extraction(data, CATS, source_text=source)
    texts = [f["text"] for f in out["facts"]]
    assert texts == ["User prefers dark mode.", "User lives in Hanoi."]
    assert out["quote_stats"]["facts_dropped"] == 1
    assert out["quote_stats"]["facts_unquoted"] == 1


def test_invalid_valid_from_becomes_null():
    source = "I moved yesterday."
    data = {
        "summary": "ignored",
        "quotes": ["I moved yesterday."],
        "category": "personal",
        "facts": [{"text": "User moved.", "quote": "I moved yesterday.", "valid_from": "yesterday"}],
    }
    out = validate_extraction(data, CATS, source_text=source)
    assert out["facts"][0]["valid_from"] is None
    assert out["facts"][0]["valid_from_invalid"] is True


def test_legacy_summary_without_quotes():
    source = "I prefer dark mode."
    data = {"summary": "User prefers dark mode.", "category": "preferences", "facts": []}
    out = validate_extraction(data, CATS, source_text=source)
    assert out["summary"] == "User prefers dark mode."
    assert out["summary_source"] == "summary"
    assert out["quote_stats"]["provided"] == 0

