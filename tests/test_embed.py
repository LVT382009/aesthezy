from __future__ import annotations

import json

import numpy as np
import pytest

from aesthezy import config, models
from aesthezy.embed import Embedder, RemoteEmbedder, Reranker, build_embedder, get_reranker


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


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_remote_embedder_request_and_query_mode(monkeypatch):
    calls = []

    def fake_urlopen(req, timeout=60):
        calls.append(req)
        body = json.loads(req.data.decode("utf-8"))
        vectors = []
        for i, _ in enumerate(body["input"]):
            vec = np.zeros(256, dtype=np.float32)
            vec[i % 256] = 2.0
            vectors.append({"index": i, "embedding": vec.tolist()})
        return _FakeResponse({"data": vectors})

    monkeypatch.setattr("aesthezy.embed.urllib.request.urlopen", fake_urlopen)
    emb = RemoteEmbedder(api_key="test-key")
    vecs = emb.encode_query(["hello", "world"])
    assert vecs.shape == (2, 256)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)
    req = calls[0]
    assert req.full_url == "https://gen.pollinations.ai/v1/embeddings"
    assert req.get_header("Authorization") == "Bearer test-key"
    body = json.loads(req.data.decode("utf-8"))
    assert body["model"] == "cohere/embed-v4.0"
    assert body["input_type"] == "query"
    assert body["dimensions"] == 256
    assert body["input"] == ["hello", "world"]

    emb.encode(["doc"])
    body2 = json.loads(calls[1].data.decode("utf-8"))
    assert body2["input_type"] == "document"


def test_remote_embedder_requires_key():
    with pytest.raises(ValueError):
        RemoteEmbedder(api_key="")
    with pytest.raises(RuntimeError):
        build_embedder({"provider": "remote", "api_key": "", "offline": False})


def test_resolve_embedding_config_remote_from_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AESTHEZY_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("AESTHEZY_EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("AESTHEZY_EMBEDDING_API_KEY", raising=False)
    config.save_file_config({"embedding": {"provider": "remote", "api_key": "test-key"}})
    cfg = config.resolve_embedding_config(None, offline=False)
    assert cfg["provider"] == "remote"
    assert cfg["model"] == "cohere/embed-v4.0"
    assert cfg["dim"] == 256
    assert cfg["base_url"] == "https://gen.pollinations.ai/v1"
    assert cfg["api_key"] == "test-key"
    assert cfg["enabled"] is True
    assert build_embedder(cfg).model_id == "cohere/embed-v4.0"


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
