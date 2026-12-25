from __future__ import annotations

import numpy as np
import pytest

from aesthezy import models
from aesthezy.embed import Embedder, Reranker, get_reranker


@pytest.mark.skipif(not models.model_present("blink"), reason="blink model not downloaded")
def test_blink_embedder_dim_norm_and_similarity():
    e = Embedder()
    assert e.dim == 256
    vecs = e.encode(["I prefer dark mode and Python 3.12.", "Tôi thích chế độ tối và Python 3.12.", "The weather is nice today."])
    assert vecs.shape == (3, 256)
    assert vecs.dtype == np.float32
    for v in vecs:
        assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-4
    related = float(vecs[0] @ vecs[1])
    unrelated = float(vecs[0] @ vecs[2])
    assert related > unrelated
    assert related > 0.4


@pytest.mark.skipif(not models.model_present("mmarco"), reason="mmarco reranker not downloaded")
def test_mmarco_reranker_orders_relevant_first():
    r = get_reranker()
    assert r is not None
    scores = r.score(
        "What error did I hit in retain.py?",
        ["The bug was ERR_42 in retain.py on 2026-12-24.", "I prefer dark mode and Python 3.12.", "The weather is nice today."],
    )
    assert len(scores) == 3
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]
