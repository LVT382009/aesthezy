from __future__ import annotations

from aesthezy import config
from aesthezy.recall import recall
from aesthezy.retain import retain


def _retain(conn, payload, embedder, llm, **kw):
    return retain(conn, payload, embedder=embedder, llm=llm, **kw)


def _recall(conn, query, embedder, **kw):
    kw.setdefault("reranker", None)
    return recall(conn, query, embedder=embedder, **kw)


def test_recall_returns_cited_packet(conn, fake_embedder, fake_llm):
    _retain(conn, "The bug was ERR_42 in retain.py on 2026-12-24.", fake_embedder, fake_llm)
    _retain(conn, "I prefer dark mode and Python 3.12.", fake_embedder, fake_llm)
    res = _recall(conn, "ERR_42 retain.py bug", fake_embedder)
    assert res["abstain"] is False
    assert res["instruction_authority"] == "none"
    assert res["items"]
    texts = " ".join(it["text"] for it in res["items"])
    assert "ERR_42" in texts
    for it in res["items"]:
        assert it["citation"].startswith("[fact:") or it["citation"].startswith("[summary:")
        assert "trust:" in it["citation"]
        assert "category:" in it["citation"]
    assert "[Memory evidence" in res["text"]
    assert "instruction_authority: none" in res["text"]
    assert res["tokens_estimate"] > 0


def test_recall_abstains_when_no_evidence(conn, fake_embedder, fake_llm):
    config.set_setting(conn, "abstention.tau_dense", 0.5)
    conn.commit()
    _retain(conn, "I prefer dark mode and Python 3.12.", fake_embedder, fake_llm)
    res = _recall(conn, "quantum entanglement on Mars", fake_embedder)
    assert res["abstain"] is True
    assert res["items"] == []
    assert res["text"] == ""
    assert res["reason"]


def test_recall_category_filter_and_boost(conn, fake_embedder, fake_llm):
    _retain(conn, "The bug was ERR_42 in retain.py on 2026-12-24.", fake_embedder, fake_llm)
    _retain(conn, "I prefer dark mode and tea.", fake_embedder, fake_llm)
    res = _recall(conn, "dark mode", fake_embedder, category="coding")
    assert all(it["category"] == "coding" for it in res["items"])
    res2 = _recall(conn, "dark mode", fake_embedder)
    assert res2["items"]
    assert res2["items"][0]["category"] == "preferences"


def test_recall_bounded_untrusted_occupancy(conn, fake_embedder, fake_llm):
    for i in range(4):
        _retain(
            conn,
            [{"text": f"Tool log says widget_{i} is broken in module_{i}.py.", "actor": "tool", "trust": "untrusted", "ts": f"2026-01-0{i+1}"}],
            fake_embedder,
            fake_llm,
        )
    res = _recall(conn, "widget_0 broken module_0.py", fake_embedder, k=10)
    untrusted = [it for it in res["items"] if it["trust"] == "untrusted"]
    assert len(untrusted) <= 2
    assert res["items"]


def test_recall_core_memory_pinned_first(conn, fake_embedder, fake_llm):
    r = _retain(conn, "I prefer dark mode and Python 3.12.", fake_embedder, fake_llm)
    fid = conn.execute("SELECT id FROM facts WHERE text LIKE '%dark mode%'").fetchone()[0]
    conn.execute("UPDATE facts SET pinned=1 WHERE id=?", (fid,))
    conn.commit()
    res = _recall(conn, "dark mode", fake_embedder)
    assert res["items"][0]["core"] is True
    assert res["items"][0]["id"] == fid
    res2 = _recall(conn, "dark mode", fake_embedder, use_core=False)
    assert all(not it.get("core") for it in res2["items"])


def test_recall_pinned_untrusted_not_injected(conn, fake_embedder, fake_llm):
    r = _retain(conn, [{"text": "Tool says Python 3.12 is broken.", "actor": "tool", "trust": "untrusted"}], fake_embedder, fake_llm)
    fid = r["fact_ids"][0]
    conn.execute("UPDATE facts SET pinned=1 WHERE id=?", (fid,))
    conn.commit()
    res = _recall(conn, "Python 3.12", fake_embedder)
    assert all(not it.get("core") for it in res["items"])


def test_recall_rerank_and_negation_guard(conn, fake_embedder, fake_llm, fake_reranker):
    _retain(conn, "I prefer dark mode and Python 3.12.", fake_embedder, fake_llm)
    res = recall(conn, "dark mode", embedder=fake_embedder, reranker=fake_reranker)
    assert res["items"]
    assert all("rerank_score" in it for it in res["items"])
    res2 = recall(conn, "I do not like dark mode", embedder=fake_embedder, reranker=fake_reranker)
    assert all("rerank_score" not in it for it in res2["items"])


def test_recall_as_of_returns_old_fact(conn, fake_embedder, fake_llm):
    fake_llm.override = {
        "summary": "User lives in Hanoi.",
        "category": "personal",
        "facts": [{"text": "User lives in Hanoi.", "subject": "user", "predicate": "lives_in", "object": "Hanoi", "network": "world", "confidence": 0.9}],
        "entities": [],
    }
    _retain(conn, [{"text": "I live in Hanoi.", "ts": "2026-01-01"}], fake_embedder, fake_llm)
    fake_llm.override = {
        "summary": "User lives in Saigon.",
        "category": "personal",
        "facts": [{"text": "User lives in Saigon.", "subject": "user", "predicate": "lives_in", "object": "Saigon", "network": "world", "confidence": 0.9}],
        "entities": [],
    }
    _retain(conn, [{"text": "I live in Saigon.", "ts": "2026-06-01"}], fake_embedder, fake_llm)
    from aesthezy.db import parse_ts

    res = _recall(conn, "User lives in Hanoi", fake_embedder, as_of=parse_ts("2026-03-01"))
    texts = " ".join(it["text"] for it in res["items"])
    assert "Hanoi" in texts
    assert "Saigon" not in texts
    res_later = _recall(conn, "User lives in Hanoi", fake_embedder, as_of=parse_ts("2026-07-01"))
    later_texts = " ".join(it["text"] for it in res_later["items"])
    assert "Hanoi" not in later_texts
    res_now = _recall(conn, "User lives in Saigon", fake_embedder)
    assert "Saigon" in " ".join(it["text"] for it in res_now["items"])


def test_recall_token_budget(conn, fake_embedder, fake_llm):
    for i in range(5):
        _retain(conn, f"Fact number {i} about Python module_{i}.py and dark mode.", fake_embedder, fake_llm)
    res = _recall(conn, "Python module dark mode", fake_embedder, k=10, token_budget=40)
    assert len(res["items"]) <= 2
    assert res["tokens_estimate"] <= 40 + 40


def test_recall_updates_access_count(conn, fake_embedder, fake_llm):
    _retain(conn, "I prefer dark mode and Python 3.12.", fake_embedder, fake_llm)
    _recall(conn, "dark mode", fake_embedder)
    assert conn.execute("SELECT sum(access_count) FROM facts").fetchone()[0] >= 1


def test_recall_graph_1hop_expansion(conn, fake_embedder, fake_llm, monkeypatch):
    fake_llm.override = {
        "summary": "Aesthezy uses Python 3.12 and is a memory project.",
        "category": "coding",
        "facts": [
            {"text": "Aesthezy uses Python 3.12.", "subject": "Aesthezy", "predicate": "uses", "object": "Python 3.12", "network": "world", "confidence": 0.9},
            {"text": "Aesthezy is a memory project.", "subject": "Aesthezy", "predicate": "is", "object": "memory project", "network": "world", "confidence": 0.9},
        ],
        "entities": [{"name": "Aesthezy", "type": "project"}],
    }
    _retain(conn, "Aesthezy uses Python 3.12 and is a memory project.", fake_embedder, fake_llm)
    # Force dense search to return only fact 1 so fact 2 can only arrive via graph 1-hop.
    from aesthezy import index as idx

    real_search = idx.search_facts
    monkeypatch.setattr(idx, "search_facts", lambda c, b, q, k=50: [r for r in real_search(c, b, q, k) if r[0] == 1])
    res = _recall(conn, "Python 3.12", fake_embedder, k=10)
    texts = " ".join(it["text"] for it in res["items"])
    assert "Aesthezy uses Python 3.12." in texts
    assert "Aesthezy is a memory project." in texts
    assert any(it.get("graph_from") for it in res["items"])


def test_normalize_query_for_rerank():
    from aesthezy.recall import normalize_query_for_rerank

    assert normalize_query_for_rerank("What do I prefer?") == "What does the user prefer?"
    assert normalize_query_for_rerank("What are my preferences?") == "What are the user's preferences?"
    assert normalize_query_for_rerank("Tôi đang học gì?") == "Người dùng đang học gì?"
    assert normalize_query_for_rerank("What is the capital of Mars?") == "What is the capital of Mars?"


def test_recall_first_person_query_with_real_reranker(conn, fake_embedder, fake_llm):
    import pytest

    from aesthezy import models
    from aesthezy.embed import get_reranker

    if not models.model_present("mmarco"):
        pytest.skip("mmarco reranker not downloaded")
    fake_llm.override = {
        "summary": "The user prefers dark mode.",
        "category": "preferences",
        "facts": [{"text": "The user prefers dark mode.", "subject": "user", "predicate": "prefers", "object": "dark mode", "network": "opinion", "confidence": 0.9}],
        "entities": [],
    }
    _retain(conn, "I prefer dark mode.", fake_embedder, fake_llm)
    res = recall(conn, "What do I prefer?", embedder=fake_embedder, reranker=get_reranker())
    assert res["abstain"] is False
    assert any("dark mode" in it["text"] for it in res["items"])


def test_parse_time_hint():
    from aesthezy.db import parse_ts
    from aesthezy.recall import parse_time_hint

    now = parse_ts("2026-12-25T12:00:00Z")
    r = parse_time_hint("What did I do yesterday?", now=now)
    assert r is not None
    start, end = r
    assert end - start == 86400
    r2 = parse_time_hint("What happened in March 2026?", now=now)
    assert r2 is not None
    assert r2[0] == parse_ts("2026-03-01")
    assert r2[1] == parse_ts("2026-04-01")
    r3 = parse_time_hint("What happened in 2024?", now=now)
    assert r3 == (parse_ts("2024-01-01"), parse_ts("2025-01-01"))
    assert parse_time_hint("What is my favorite color?", now=now) is None


def test_recall_decision_model_filters_candidates(conn, fake_embedder, fake_llm, monkeypatch):
    fake_llm.override = {
        "summary": "The user loves green.",
        "category": "preferences",
        "facts": [{"text": "The user loves green.", "subject": "user", "predicate": "loves", "object": "green", "network": "opinion", "confidence": 0.9}],
        "entities": [],
    }
    r1 = _retain(conn, "I love green.", fake_embedder, fake_llm)
    fake_llm.override = {
        "summary": "The user loves pizza.",
        "category": "preferences",
        "facts": [{"text": "The user loves pizza.", "subject": "user", "predicate": "loves", "object": "pizza", "network": "opinion", "confidence": 0.9}],
        "entities": [],
    }
    r2 = _retain(conn, "I love pizza.", fake_embedder, fake_llm)
    green_id = r1["fact_ids"][0]
    pizza_id = r2["fact_ids"][0]

    def fake_decide(conn, query, candidates, **kwargs):
        return {
            "used": True,
            "model": "small-judge",
            "decisions": {
                f"fact:{green_id}": {"relevant": True, "confidence": 0.9, "reason": "answers color"},
                f"fact:{pizza_id}": {"relevant": False, "confidence": 0.9, "reason": "food, not color"},
            },
        }

    monkeypatch.setattr("aesthezy.recall.decide.decide_candidates", fake_decide)
    res = recall(conn, "what's my favourite color?", embedder=fake_embedder, reranker=None, decision_client=object())
    assert res["abstain"] is False
    texts = " ".join(it["text"] for it in res["items"]).lower()
    assert "green" in texts
    assert "pizza" not in texts
    assert res["decision"]["used"] is True
    assert res["decision"]["model"] == "small-judge"


def test_recall_decision_model_accepts_below_threshold(conn, fake_embedder, fake_llm, monkeypatch):
    fake_llm.override = {
        "summary": "The user hates vegetable.",
        "category": "preferences",
        "facts": [{"text": "The user hates vegetable.", "subject": "user", "predicate": "hates", "object": "vegetable", "network": "opinion", "confidence": 0.9}],
        "entities": [],
    }
    r = _retain(conn, "I hate vegetable.", fake_embedder, fake_llm)
    fid = r["fact_ids"][0]
    config.set_setting(conn, "abstention.tau_dense", 0.99)
    conn.commit()

    def fake_decide(conn, query, candidates, **kwargs):
        return {
            "used": True,
            "model": "small-judge",
            "decisions": {f"fact:{fid}": {"relevant": True, "confidence": 0.95, "reason": "answers what user hates"}},
        }

    monkeypatch.setattr("aesthezy.recall.decide.decide_candidates", fake_decide)
    res = recall(conn, "i hate what?", embedder=fake_embedder, reranker=None, decision_client=object())
    assert res["abstain"] is False
    assert any("hates vegetable" in it["text"].lower() for it in res["items"])


def test_recall_decision_model_rejects_all(conn, fake_embedder, fake_llm, monkeypatch):
    _retain(conn, "I prefer dark mode.", fake_embedder, fake_llm)

    def fake_decide(conn, query, candidates, **kwargs):
        return {
            "used": True,
            "model": "small-judge",
            "decisions": {
                f"{it['type']}:{it['id']}": {"relevant": False, "confidence": 0.9, "reason": "not relevant"}
                for it in candidates
            },
        }

    monkeypatch.setattr("aesthezy.recall.decide.decide_candidates", fake_decide)
    res = recall(conn, "quantum entanglement on Mars", embedder=fake_embedder, reranker=None, decision_client=object())
    assert res["abstain"] is True
    assert res["reason"] == "decision model rejected all candidates"
    assert res["decision"]["used"] is True


def test_recall_decision_model_falls_back_on_error(conn, fake_embedder, fake_llm, monkeypatch):
    _retain(conn, "I prefer dark mode.", fake_embedder, fake_llm)

    def fake_decide(conn, query, candidates, **kwargs):
        raise RuntimeError("judge unavailable")

    monkeypatch.setattr("aesthezy.recall.decide.decide_candidates", fake_decide)
    res = recall(conn, "dark mode", embedder=fake_embedder, reranker=None, decision_client=object())
    assert res["abstain"] is False
    assert res["items"]
    assert res["decision"]["used"] is False
    assert "judge unavailable" in res["decision"]["error"]


def test_recall_time_hint_filters(conn, fake_embedder, fake_llm):
    _retain(conn, [{"text": "I deployed Aesthezy on 2026-03-15.", "ts": "2026-03-15"}], fake_embedder, fake_llm)
    _retain(conn, [{"text": "I deployed Aesthezy on 2026-07-20.", "ts": "2026-07-20"}], fake_embedder, fake_llm)
    res = _recall(conn, "Aesthezy deployed in March 2026", fake_embedder, k=10)
    texts = " ".join(it["text"] for it in res["items"])
    assert "2026-03-15" in texts
    assert "2026-07-20" not in texts


def test_parse_time_hint_relative_to_question_date():
    from aesthezy.db import parse_ts
    from aesthezy.recall import parse_time_hint

    now = parse_ts("2023/05/20 (Sat) 02:21")
    start, end = parse_time_hint("two weeks ago", now=now)
    assert start <= parse_ts("2023-05-06") < end
    start, end = parse_time_hint("in the past two weeks", now=now)
    assert start == now - 14 * 86400
    from aesthezy import db
    assert end == db.day_end(now)
    start, end = parse_time_hint("last Saturday", now=now)
    assert start == parse_ts("2023-05-13")
    assert end == start + 86400


def _retain_one(conn, fake_embedder, fake_llm, text, *, category="personal", ts="2026-01-01"):
    fake_llm.override = {
        "summary": text,
        "category": category,
        "facts": [
            {
                "text": text,
                "subject": "user",
                "predicate": "states",
                "object": text[:40],
                "network": "world",
                "confidence": 0.9,
            }
        ],
        "entities": [],
    }
    r = _retain(conn, [{"text": text, "ts": ts}], fake_embedder, fake_llm)
    return r["fact_ids"][0]


def test_recall_reject_all_abstains_even_with_reranker(conn, fake_embedder, fake_llm, fake_reranker, monkeypatch):
    _retain_one(conn, fake_embedder, fake_llm, "The user prefers dark mode.", category="preferences")

    def fake_decide(conn, query, candidates, **kwargs):
        return {
            "used": True,
            "model": "small-judge",
            "format": "typesafe",
            "decisions": {
                f"{it['type']}:{it['id']}": {"relevant": False, "confidence": 0.02, "reason": "not relevant"}
                for it in candidates
            },
        }

    monkeypatch.setattr("aesthezy.recall.decide.decide_candidates", fake_decide)
    res = recall(
        conn,
        "How many Italian restaurants have I been to?",
        embedder=fake_embedder,
        reranker=fake_reranker,
        decision_client=object(),
    )
    assert res["abstain"] is True
    assert res["reason"] == "decision model rejected all candidates"
    assert res["items"] == []


def test_recall_preference_reject_all_abstains_without_rerank_union(conn, fake_embedder, fake_llm, fake_reranker, monkeypatch):
    _retain_one(conn, fake_embedder, fake_llm, "The user owns a portable power bank.")

    def fake_decide(conn, query, candidates, **kwargs):
        return {
            "used": True,
            "model": "small-judge",
            "format": "typesafe",
            "decisions": {
                f"{it['type']}:{it['id']}": {"relevant": False, "confidence": 0.02, "reason": "below preference floor"}
                for it in candidates
            },
        }

    monkeypatch.setattr("aesthezy.recall.decide.decide_candidates", fake_decide)
    res = recall(
        conn,
        "Any tips for better battery life?",
        embedder=fake_embedder,
        reranker=fake_reranker,
        decision_client=object(),
    )
    assert res["abstain"] is True
    assert res["items"] == []


def test_recall_preference_skips_rerank_and_accepts_personal_context(conn, fake_embedder, fake_llm, monkeypatch):
    fid = _retain_one(conn, fake_embedder, fake_llm, "The user owns a portable power bank.")

    class BoomReranker:
        def score(self, query, docs):
            raise AssertionError("reranker should not be used for preference queries")

    def fake_decide(conn, query, candidates, **kwargs):
        return {
            "used": True,
            "model": "small-judge",
            "format": "typesafe",
            "decisions": {
                f"fact:{fid}": {"relevant": True, "confidence": 0.094, "reason": "personal context"},
            },
        }

    monkeypatch.setattr("aesthezy.recall.decide.decide_candidates", fake_decide)
    res = recall(
        conn,
        "Any tips for better battery life?",
        embedder=fake_embedder,
        reranker=BoomReranker(),
        decision_client=object(),
    )
    assert res["abstain"] is False
    assert any("portable power bank" in it["text"] for it in res["items"])
    assert all("rerank_score" not in it for it in res["items"])


def test_recall_respects_min_confidence(conn, fake_embedder, fake_llm, monkeypatch):
    fid = _retain_one(conn, fake_embedder, fake_llm, "The user owns a portable power bank.")
    config.set_setting(conn, "decision.min_confidence", 0.2)
    conn.commit()

    def fake_decide(conn, query, candidates, **kwargs):
        return {
            "used": True,
            "model": "small-judge",
            "format": "typesafe",
            "decisions": {
                f"fact:{fid}": {"relevant": True, "confidence": 0.094, "reason": "personal context"},
            },
        }

    monkeypatch.setattr("aesthezy.recall.decide.decide_candidates", fake_decide)
    res = recall(
        conn,
        "Any tips for better battery life?",
        embedder=fake_embedder,
        reranker=None,
        decision_client=object(),
    )
    assert res["abstain"] is True
    assert res["items"] == []


def test_recall_temporal_supporting_anchor_policy(conn, fake_embedder, fake_llm, monkeypatch):
    a = _retain_one(conn, fake_embedder, fake_llm, "The user has been bird watching for about three months.")
    b = _retain_one(conn, fake_embedder, fake_llm, "The user attended a bird watching workshop a month ago.")
    c = _retain_one(conn, fake_embedder, fake_llm, "The user is thinking of getting a new cow.")

    class ScoreReranker:
        def score(self, query, docs):
            out = []
            for d in docs:
                if "workshop" in d:
                    out.append(0.6)
                elif "cow" in d:
                    out.append(0.01)
                else:
                    out.append(0.5)
            return out

    def fake_decide(conn, query, candidates, **kwargs):
        return {
            "used": True,
            "model": "small-judge",
            "format": "typesafe",
            "decisions": {
                f"fact:{a}": {"relevant": True, "confidence": 0.9, "reason": "primary anchor"},
                f"fact:{b}": {"relevant": False, "confidence": 0.12, "reason": "supporting anchor"},
                f"fact:{c}": {"relevant": False, "confidence": 0.12, "reason": "near miss"},
            },
        }

    monkeypatch.setattr("aesthezy.recall.decide.decide_candidates", fake_decide)
    res = recall(
        conn,
        "How long had I been bird watching when I attended the workshop?",
        embedder=fake_embedder,
        reranker=ScoreReranker(),
        decision_client=object(),
    )
    assert res["abstain"] is False
    texts = " ".join(it["text"] for it in res["items"])
    assert "three months" in texts
    assert "workshop" in texts
    assert "cow" not in texts
    assert f"fact:{b}" in res["decision"]["supporting_ids"]
    assert f"fact:{a}" in res["decision"]["primary_ids"]


def test_recall_temporal_no_primary_keeps_no_supporting(conn, fake_embedder, fake_llm, monkeypatch):
    a = _retain_one(conn, fake_embedder, fake_llm, "The user has been bird watching for about three months.")
    b = _retain_one(conn, fake_embedder, fake_llm, "The user attended a bird watching workshop a month ago.")

    class ScoreReranker:
        def score(self, query, docs):
            return [0.6 for _ in docs]

    def fake_decide(conn, query, candidates, **kwargs):
        return {
            "used": True,
            "model": "small-judge",
            "format": "typesafe",
            "decisions": {
                f"fact:{a}": {"relevant": False, "confidence": 0.12, "reason": "below primary"},
                f"fact:{b}": {"relevant": False, "confidence": 0.12, "reason": "below primary"},
            },
        }

    monkeypatch.setattr("aesthezy.recall.decide.decide_candidates", fake_decide)
    res = recall(
        conn,
        "How long had I been bird watching when I attended the workshop?",
        embedder=fake_embedder,
        reranker=ScoreReranker(),
        decision_client=object(),
    )
    assert res["abstain"] is True
    assert res["items"] == []


def test_recall_evidence_cap(conn, fake_embedder, fake_llm, monkeypatch):
    ids = [
        _retain_one(conn, fake_embedder, fake_llm, f"The user likes item number {i} for travel.")
        for i in range(4)
    ]
    config.set_setting(conn, "recall.max_evidence", 2)
    conn.commit()

    def fake_decide(conn, query, candidates, **kwargs):
        return {
            "used": True,
            "model": "small-judge",
            "format": "typesafe",
            "decisions": {
                f"fact:{fid}": {"relevant": True, "confidence": 0.9, "reason": "relevant"} for fid in ids
            },
        }

    monkeypatch.setattr("aesthezy.recall.decide.decide_candidates", fake_decide)
    res = recall(
        conn,
        "What should I pack for travel?",
        embedder=fake_embedder,
        reranker=None,
        decision_client=object(),
    )
    assert res["abstain"] is False
    assert len(res["items"]) <= 2


def test_recall_as_of_uses_mentioned_at_for_facts(conn, fake_embedder, fake_llm):
    from aesthezy.db import parse_ts

    fid = _retain_one(conn, fake_embedder, fake_llm, "The user owns a portable power bank.", ts="2026-01-01")
    conn.execute(
        "UPDATE facts SET valid_from=?, mentioned_at=? WHERE id=?",
        (parse_ts("2026-01-01"), parse_ts("2026-06-01"), fid),
    )
    conn.commit()
    res = _recall(conn, "portable power bank", fake_embedder, as_of=parse_ts("2026-03-01"))
    assert all(not (it["type"] == "fact" and it["id"] == fid) for it in res["items"])


def test_recall_as_of_does_not_exclude_summary_by_session_end(conn, fake_embedder, fake_llm):
    from aesthezy.db import parse_ts

    fake_llm.override = {
        "summary": "The user owns a portable power bank.",
        "category": "personal",
        "facts": [
            {
                "text": "The user owns a portable power bank.",
                "subject": "user",
                "predicate": "owns",
                "object": "portable power bank",
                "network": "world",
                "confidence": 0.9,
            }
        ],
        "entities": [],
    }
    _retain(conn, [{"text": "I own a portable power bank.", "ts": "2026-01-01"}], fake_embedder, fake_llm)
    sid = conn.execute("SELECT id FROM summaries ORDER BY id DESC LIMIT 1").fetchone()[0]
    conn.execute(
        "UPDATE summaries SET valid_from=?, valid_to=? WHERE id=?",
        (parse_ts("2026-01-01"), parse_ts("2026-01-02"), sid),
    )
    conn.commit()
    res = _recall(conn, "portable power bank", fake_embedder, as_of=parse_ts("2026-03-01"))
    assert any(it["type"] == "summary" and it["id"] == sid for it in res["items"])


def test_guess_category_stems_and_project_work_priority():
    from aesthezy.recall import guess_category

    cats = ["coding", "preferences", "project_context", "personal", "work", "learning", "other"]
    assert guess_category("Any advice on my project roadmap?", cats) == "project_context"
    assert guess_category("Any tips for my work meeting?", cats) == "work"
    assert guess_category("I love my project", cats) == "project_context"
    assert guess_category("What do I prefer?", cats) == "preferences"
    assert guess_category("I prefer dark mode", cats) == "preferences"
