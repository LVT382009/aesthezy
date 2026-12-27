from __future__ import annotations

import json

from aesthezy import config
from aesthezy.decide import (
    SYSTEM_PROMPT,
    decide_candidates,
    is_comparison_query,
    is_preference_query,
    is_temporal_query,
)
from aesthezy.llm import LLMClient


def _cfg(base_url: str) -> dict:
    return {
        "base_url": base_url,
        "model": "small-judge",
        "api_key": "test-key",
        "configured": True,
        "enabled": True,
        "offline": False,
        "temperature": 0.0,
        "max_output_tokens": 500,
        "max_input_tokens": 4000,
        "timeout_s": 10,
        "max_calls_per_day": 50,
        "batch_messages": 20,
        "max_candidates": 8,
        "min_confidence": 0.0,
    }


def test_decide_candidates_parses_yes_no(conn, mock_server):
    mock_server.responses.append(
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "decisions": [
                                        {"id": "fact:1", "relevant": True, "confidence": 0.9, "reason": "answers color"},
                                        {"id": "fact:2", "relevant": False, "confidence": 0.8, "reason": "food"},
                                    ]
                                }
                            )
                        }
                    }
                ]
            },
        )
    )
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url))
    out = decide_candidates(
        conn,
        "what's my favourite color?",
        [
            {"type": "fact", "id": 1, "text": "The user loves green.", "category": "preferences", "trust": "trusted"},
            {"type": "fact", "id": 2, "text": "The user loves pizza.", "category": "preferences", "trust": "trusted"},
        ],
        client=client,
    )
    assert out["used"] is True
    assert out["model"] == "small-judge"
    assert out["decisions"]["fact:1"]["relevant"] is True
    assert out["decisions"]["fact:2"]["relevant"] is False
    prompt = mock_server.requests[-1]["body"]["messages"][1]["content"]
    assert "what's my favourite color?" in prompt
    assert "fact:1" in prompt and "fact:2" in prompt


def test_decide_candidates_accepts_numeric_ids_and_yes_strings(conn, mock_server):
    mock_server.responses.append(
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"decisions": [{"id": "3", "relevant": "yes", "reason": "direct"}]}
                            )
                        }
                    }
                ]
            },
        )
    )
    client = LLMClient(conn, cfg=_cfg(mock_server.base_url))
    out = decide_candidates(
        conn,
        "i hate what?",
        [{"type": "fact", "id": 3, "text": "The user hates vegetable.", "category": "preferences", "trust": "trusted"}],
        client=client,
    )
    assert out["decisions"]["fact:3"]["relevant"] is True


def test_decide_candidates_typesafe_noul_format(conn, mock_server):
    mock_server.responses.append(
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "c0": {"type": "noul", "noul": 0.94},
                                    "c1": {"type": "noul", "noul": 0.44},
                                }
                            )
                        }
                    }
                ]
            },
        )
    )
    cfg = _cfg(mock_server.base_url)
    cfg["model"] = "respan/span-01-lite"
    client = LLMClient(conn, cfg=cfg)
    out = decide_candidates(
        conn,
        "what's my favourite color?",
        [
            {"type": "fact", "id": 1, "text": "The user loves green.", "category": "preferences", "trust": "trusted"},
            {"type": "fact", "id": 2, "text": "The user loves pizza.", "category": "preferences", "trust": "trusted"},
        ],
        client=client,
    )
    assert out["format"] == "typesafe"
    assert out["decisions"]["fact:1"]["relevant"] is True
    assert out["decisions"]["fact:2"]["relevant"] is False
    body = mock_server.requests[-1]["body"]
    assert len(body["messages"]) == 1
    payload = json.loads(body["messages"][0]["content"])
    assert "state" in payload and "questions" in payload
    assert payload["questions"]["c0"]["type"] == "noul"
    assert "favourite color" in payload["questions"]["c0"]["instructions"]


def test_decide_candidates_typesafe_preference_threshold(conn, mock_server):
    mock_server.responses.append(
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({"c0": {"type": "noul", "noul": 0.2}})
                        }
                    }
                ]
            },
        )
    )
    cfg = _cfg(mock_server.base_url)
    cfg["model"] = "respan/span-01-lite"
    client = LLMClient(conn, cfg=cfg)
    out = decide_candidates(
        conn,
        "Any tips for better battery life?",
        [{"type": "fact", "id": 1, "text": "The user owns a portable power bank.", "category": "preferences", "trust": "trusted"}],
        client=client,
    )
    assert out["decisions"]["fact:1"]["relevant"] is True


def test_preference_query_detection_and_false_positives():
    assert is_preference_query("I've been having trouble with the battery life on my phone lately. Any tips?")
    assert is_preference_query("I was thinking about rearranging the furniture in my bedroom this weekend. Any tips?")
    assert is_preference_query("Can you recommend a good all-purpose seed mix?")
    assert is_preference_query("I'm trying to decide whether to buy a NAS device now or wait. What do you think?")
    assert is_preference_query("Cho tôi gợi ý về cách sắp xếp")
    assert not is_preference_query("What was the name of the restaurant you recommended?")
    assert not is_preference_query("Can you remind me which book you suggested?")
    assert not is_preference_query("How long had I been using the new area rug when I rearranged my living room furniture?")
    assert not is_preference_query("What did you recommend for dinner?")
    assert not is_preference_query("When did I rearrange the furniture?")


def test_temporal_and_comparison_query_detection():
    assert is_temporal_query("How long had I been bird watching when I attended the workshop?")
    assert is_temporal_query("When did I visit the museum?")
    assert is_comparison_query("Which task did I complete first, fixing the fence or purchasing three cows from Peter?")
    assert not is_comparison_query("What is my favourite color?")


def test_decide_typesafe_preference_threshold_accepts_personal_context(conn, mock_server):
    mock_server.responses.append(
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "c0": {"type": "noul", "noul": 0.094},
                                    "c1": {"type": "noul", "noul": 0.039},
                                }
                            )
                        }
                    }
                ]
            },
        )
    )
    cfg = _cfg(mock_server.base_url)
    cfg["model"] = "respan/span-01-lite"
    client = LLMClient(conn, cfg=cfg)
    out = decide_candidates(
        conn,
        "Any tips for better battery life?",
        [
            {"type": "fact", "id": 1, "text": "The user owns a portable power bank.", "category": "personal", "trust": "trusted"},
            {"type": "fact", "id": 2, "text": "The user likes bird calls.", "category": "personal", "trust": "trusted"},
        ],
        client=client,
    )
    assert out["decisions"]["fact:1"]["relevant"] is True
    assert out["decisions"]["fact:2"]["relevant"] is False
    payload = json.loads(mock_server.requests[-1]["body"]["messages"][0]["content"])
    instructions = payload["questions"]["c0"]["instructions"]
    assert "preferences, possessions, plans" in instructions
    assert "advice/tips/recommendation" in instructions


def test_decide_typesafe_preference_threshold_respects_min_confidence(conn, mock_server):
    mock_server.responses.append(
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({"c0": {"type": "noul", "noul": 0.094}})
                        }
                    }
                ]
            },
        )
    )
    cfg = _cfg(mock_server.base_url)
    cfg["model"] = "respan/span-01-lite"
    cfg["min_confidence"] = 0.2
    client = LLMClient(conn, cfg=cfg)
    out = decide_candidates(
        conn,
        "Any tips for better battery life?",
        [{"type": "fact", "id": 1, "text": "The user owns a portable power bank.", "category": "personal", "trust": "trusted"}],
        client=client,
        cfg=cfg,
    )
    assert out["decisions"]["fact:1"]["relevant"] is False


def test_decide_typesafe_non_preference_threshold_and_temporal_prompt(conn, mock_server):
    mock_server.responses.append(
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "c0": {"type": "noul", "noul": 0.5},
                                    "c1": {"type": "noul", "noul": 0.7},
                                }
                            )
                        }
                    }
                ]
            },
        )
    )
    cfg = _cfg(mock_server.base_url)
    cfg["model"] = "respan/span-01-lite"
    client = LLMClient(conn, cfg=cfg)
    out = decide_candidates(
        conn,
        "How long had I been bird watching when I attended the workshop?",
        [
            {"type": "fact", "id": 1, "text": "The user has been bird watching for about three months.", "category": "personal", "trust": "trusted"},
            {"type": "fact", "id": 2, "text": "The user attended a bird watching workshop a month ago.", "category": "personal", "trust": "trusted"},
        ],
        client=client,
    )
    assert out["decisions"]["fact:1"]["relevant"] is False
    assert out["decisions"]["fact:2"]["relevant"] is True
    payload = json.loads(mock_server.requests[-1]["body"]["messages"][0]["content"])
    instructions = payload["questions"]["c0"]["instructions"]
    assert "date, duration, order, or existence" in instructions
    assert "second event/date anchor" in instructions


def test_decide_json_min_confidence_and_preference_prompt(conn, mock_server):
    mock_server.responses.append(
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"decisions": [{"id": "fact:1", "relevant": True, "confidence": 0.1, "reason": "weak"}]}
                            )
                        }
                    }
                ]
            },
        )
    )
    cfg = _cfg(mock_server.base_url)
    cfg["min_confidence"] = 0.2
    client = LLMClient(conn, cfg=cfg)
    out = decide_candidates(
        conn,
        "Any tips for better battery life?",
        [{"type": "fact", "id": 1, "text": "The user owns a portable power bank.", "category": "personal", "trust": "trusted"}],
        client=client,
        cfg=cfg,
    )
    assert out["decisions"]["fact:1"]["relevant"] is False
    assert "advice/tips/recommendation" in SYSTEM_PROMPT
    assert "possessions" in SYSTEM_PROMPT
    assert "second event/date anchor" in SYSTEM_PROMPT


def test_resolve_decision_config_falls_back_to_main_llm(conn, monkeypatch):
    monkeypatch.setattr("aesthezy.config.load_file_config", lambda: {})
    monkeypatch.setenv("AESTHEZY_LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("AESTHEZY_LLM_MODEL", "main-model")
    monkeypatch.setenv("AESTHEZY_LLM_API_KEY", "main-key")
    monkeypatch.delenv("AESTHEZY_DECISION_MODEL", raising=False)
    monkeypatch.delenv("AESTHEZY_DECISION_BASE_URL", raising=False)
    monkeypatch.delenv("AESTHEZY_DECISION_API_KEY", raising=False)
    monkeypatch.delenv("AESTHEZY_DECISION_ENABLED", raising=False)
    config.set_setting(conn, "decision.enabled", "auto")
    conn.commit()
    cfg = config.resolve_decision_config(conn)
    assert cfg["model"] == "respan/span-01-lite"
    assert cfg["base_url"] == "https://gen.pollinations.ai/v1"
    assert cfg["api_key"] == "main-key"
    assert cfg["enabled"] is True


def test_resolve_decision_config_uses_small_model_override(conn, monkeypatch):
    monkeypatch.setattr("aesthezy.config.load_file_config", lambda: {})
    monkeypatch.setenv("AESTHEZY_LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("AESTHEZY_LLM_MODEL", "main-model")
    monkeypatch.setenv("AESTHEZY_LLM_API_KEY", "main-key")
    monkeypatch.setenv("AESTHEZY_DECISION_MODEL", "small-judge")
    monkeypatch.setenv("AESTHEZY_DECISION_BASE_URL", "https://small.test/v1")
    monkeypatch.setenv("AESTHEZY_DECISION_API_KEY", "small-key")
    cfg = config.resolve_decision_config(conn)
    assert cfg["model"] == "respan/span-01-lite"
    assert cfg["base_url"] == "https://gen.pollinations.ai/v1"
    assert cfg["api_key"] == "small-key"
