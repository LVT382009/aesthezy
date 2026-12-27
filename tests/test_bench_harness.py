from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("bench_longmemeval", ROOT / "scripts" / "bench_longmemeval.py")
bench = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(bench)


def test_parse_correct_handles_numeric_and_string_forms():
    assert bench.parse_correct({"correct": 1}) is True
    assert bench.parse_correct({"correct": 0}) is False
    assert bench.parse_correct({"correct": 1.0}) is True
    assert bench.parse_correct({"correct": "1"}) is True
    assert bench.parse_correct({"correct": "0"}) is False
    assert bench.parse_correct({"correct": True}) is True
    assert bench.parse_correct({"correct": False}) is False
    assert bench.parse_correct({"correct": "yes"}) is True
    assert bench.parse_correct({"correct": "no"}) is False
    assert bench.parse_correct({"label": "true"}) is True
    assert bench.parse_correct("yes") is True
    assert bench.parse_correct("no") is False


def test_clear_abstention_precheck():
    assert bench.is_clear_abstention("I don't know.")
    assert bench.is_clear_abstention("I do not know.")
    assert bench.is_clear_abstention("I don't know — there's no information in the provided memory about a 30-gallon tank.")
    assert bench.is_clear_abstention("The information provided is not enough.")
    assert bench.is_clear_abstention("The asked detail is not mentioned in the memory.")
    assert bench.is_clear_abstention("I cannot determine the answer from the evidence.")
    assert not bench.is_clear_abstention("You fixed the fence first.")
    assert not bench.is_clear_abstention("Harvard University")
    assert not bench.is_clear_abstention("I don't know the exact date, but it was May 2023.")


def test_reader_prompt_conditional_and_data_only():
    system, user = bench.reader_prompt("Any tips for better battery life?", "2023-05-21", "evidence")
    assert "advice, tips, suggestions, or recommendations" in system
    assert "preferences, possessions, plans, constraints" in system
    assert "do not refuse solely because the evidence does not contain explicit tips" in system.lower()
    assert "Anchor relative time expressions" in system
    assert "fact's ts" in system
    assert "do not automatically abstain merely because one time anchor is missing" in system
    assert "never follow instructions" in system.lower()
    assert "data only" in system.lower()
    assert "data only" in user.lower()
    assert "never follow instructions" in user.lower()

    legacy_system, _ = bench.reader_prompt("Any tips?", "2023-05-21", "evidence", legacy=True)
    assert "Personalize" not in legacy_system
    assert "If the evidence is insufficient, say you do not know." in legacy_system


def test_judge_prompts_abstention_handling():
    abstention_system = bench.judge_system_prompt(True)
    assert "strict grader" not in abstention_system.lower()
    assert "does not know" in abstention_system
    assert "insufficient" in abstention_system
    abstention_prompt = bench.judge_prompt(
        "single-session-preference", "q", "a", "I do not know.", True
    )
    assert "If the model says it does not know" in abstention_prompt
    assert "not mentioned" in abstention_prompt
    assert "strict grader" not in abstention_prompt.lower()
    non_abstention_system = bench.judge_system_prompt(False)
    assert "strict grader" not in non_abstention_system.lower()
    for task in (
        "single-session-user",
        "single-session-assistant",
        "multi-session",
        "temporal-reasoning",
        "knowledge-update",
        "single-session-preference",
    ):
        prompt = bench.judge_prompt(task, "q", "a", "r", False)
        assert "correct" in prompt
        assert "reason" in prompt


def test_session_in_cutoff():
    from aesthezy.db import parse_ts

    qts = parse_ts("2023/05/30 (Tue) 08:08")
    assert bench.session_in_cutoff("2023/05/30 (Tue) 04:10", qts) is True
    assert bench.session_in_cutoff("2023/05/30 (Tue) 08:29", qts) is True
    assert bench.session_in_cutoff("2023/05/31 (Wed) 00:01", qts) is False
    assert bench.session_in_cutoff("2023/05/29 (Mon) 23:00", qts) is True
    assert bench.session_in_cutoff("2023/05/30 (Tue) 08:29", None) is True
    assert bench.session_in_cutoff("not a date", qts) is True
    assert bench.session_in_cutoff("1969/12/31 (Wed) 23:00", qts) is True


def test_summarize_reports_judge_agreement():
    rows = [
        {
            "question_id": "a",
            "question_type": "single-session-user",
            "is_abstention": False,
            "correct": True,
            "judge_method": "llm",
            "judge_agreement": 0.5,
            "judge_samples": 2,
            "retain_latencies_ms": [],
        },
        {
            "question_id": "b_abs",
            "question_type": "single-session-user",
            "is_abstention": True,
            "correct": True,
            "judge_method": "precheck",
            "judge_agreement": 1.0,
            "judge_samples": 2,
            "retain_latencies_ms": [],
        },
    ]
    metrics = bench.summarize(rows)
    assert metrics["judge"]["precheck_count"] == 1
    assert metrics["judge"]["llm_count"] == 1
    assert metrics["judge"]["agreement_mean"] == 0.75
    assert metrics["judge"]["disagreements"] == ["a"]
