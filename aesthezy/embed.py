"""Local encoders: blink (model2vec), mMARCO reranker (ONNX), granite deep tier (ONNX, optional)."""
from __future__ import annotations

import os
import threading
from typing import Any

import numpy as np

from . import models

_LOCK = threading.Lock()
_EMBEDDER: "Embedder | None" = None
_RERANKER: "Reranker | None" = None
_RERANKER_TRIED = False
_GRANITE: "GraniteEmbedder | None" = None


class Embedder:
    model_id = "minishlab/blink-multilingual-64M-int8"
    dim = 256

    def __init__(self, model_dir: str | None = None) -> None:
        from model2vec import StaticModel  # type: ignore

        d = model_dir or str(models.model_dir("blink"))
        if not os.path.isdir(d):
            raise FileNotFoundError(
                f"blink model not found at {d}. Run: aesthezy models pull blink"
            )
        self.model = StaticModel.from_pretrained(d)
        self.dim = int(getattr(self.model, "dim", 256) or 256)

    def encode(self, texts: list[str] | str) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self.model.encode(texts)
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vecs / norms).astype(np.float32)


class Reranker:
    model_id = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

    def __init__(self, onnx_path: str, tokenizer_path: str, max_length: int = 512) -> None:
        import onnxruntime as ort  # type: ignore
        from tokenizers import Tokenizer  # type: ignore

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
        self.session = ort.InferenceSession(
            onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=max_length)
        pad_id = self.tokenizer.token_to_id("<pad>")
        self.tokenizer.enable_padding(pad_id=pad_id if pad_id is not None else 1, pad_token="<pad>")
        self.max_length = max_length

    def score(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        pairs = [(query, d) for d in docs]
        encs = self.tokenizer.encode_batch(pairs)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feeds: dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(ids)
        out = self.session.run(None, feeds)[0]
        logits = np.asarray(out, dtype=np.float32).reshape(-1)
        probs = 1.0 / (1.0 + np.exp(-logits))
        return [float(x) for x in probs]


class GraniteEmbedder:
    model_id = "ibm-granite/granite-embedding-97m-multilingual-r2"
    dim = 384

    def __init__(self, onnx_path: str, tokenizer_path: str, max_length: int = 2048) -> None:
        import onnxruntime as ort  # type: ignore
        from tokenizers import Tokenizer  # type: ignore

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
        self.session = ort.InferenceSession(
            onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=max_length)
        pad_id = self.tokenizer.token_to_id("<pad>")
        self.tokenizer.enable_padding(pad_id=pad_id if pad_id is not None else 0, pad_token="<pad>")
        self.dim = 384

    def encode(self, texts: list[str] | str) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        encs = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feeds: dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(ids)
        out = self.session.run(None, feeds)[0]
        arr = np.asarray(out, dtype=np.float32)
        if arr.ndim == 3:
            vecs = arr[:, 0, :]
        else:
            vecs = arr
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vecs / norms).astype(np.float32)


def get_embedder() -> Embedder:
    global _EMBEDDER
    with _LOCK:
        if _EMBEDDER is None:
            _EMBEDDER = Embedder()
        return _EMBEDDER


def set_embedder(embedder: Any) -> None:
    """Test hook: inject a custom embedder."""
    global _EMBEDDER
    _EMBEDDER = embedder


def get_reranker() -> Reranker | None:
    global _RERANKER, _RERANKER_TRIED
    if os.environ.get("AESTHEZY_DISABLE_RERANKER", "").strip().lower() in {"1", "true", "yes"}:
        return None
    with _LOCK:
        if _RERANKER_TRIED:
            return _RERANKER
        _RERANKER_TRIED = True
        try:
            onnx_path = models.find_file("mmarco", "model_quint8_avx2.onnx")
            tok_path = models.find_file("mmarco", "tokenizer.json")
            if onnx_path is None or tok_path is None:
                _RERANKER = None
            else:
                _RERANKER = Reranker(str(onnx_path), str(tok_path))
        except Exception:
            _RERANKER = None
        return _RERANKER


def set_reranker(reranker: Any) -> None:
    """Test hook: inject a custom reranker (or None)."""
    global _RERANKER, _RERANKER_TRIED
    _RERANKER = reranker
    _RERANKER_TRIED = True


def get_granite() -> GraniteEmbedder | None:
    global _GRANITE
    with _LOCK:
        if _GRANITE is None:
            onnx_path = models.find_file("granite", "model_quint8_avx2.onnx")
            tok_path = models.find_file("granite", "tokenizer.json")
            if onnx_path is None or tok_path is None:
                return None
            try:
                _GRANITE = GraniteEmbedder(str(onnx_path), str(tok_path))
            except Exception:
                return None
        return _GRANITE
