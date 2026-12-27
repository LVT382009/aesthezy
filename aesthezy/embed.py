"""Embedding providers: local blink (model2vec) and hosted Cohere Embed v4; mMARCO reranker."""
from __future__ import annotations

import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import numpy as np

from . import config, models


class EmbeddingError(RuntimeError):
    pass


class EmbeddingHTTPError(EmbeddingError):
    pass


class EmbeddingBillingError(EmbeddingError):
    pass


class EmbeddingContentionError(EmbeddingError):
    pass


_CONTENTION_PHRASES = (
    "other requests in progress",
    "requests in progress",
    "wait for them to finish",
    "send fewer at once",
    "concurrent",
)
_BILLING_PHRASES = (
    "insufficient balance",
    "top up",
    "needs $",
    "available balance",
    "credit",
    "quota",
    "payment",
)


def classify_http_error(status: int, detail: str) -> str:
    """Classify an embedding HTTP error: contention, billing, retryable, non_retryable."""
    text = str(detail or "").lower()
    if int(status) == 402:
        if any(p in text for p in _CONTENTION_PHRASES):
            return "contention"
        if any(p in text for p in _BILLING_PHRASES):
            return "billing"
        return "non_retryable"
    if int(status) == 429 or 500 <= int(status) <= 599:
        return "retryable"
    return "non_retryable"


def _retry_after_seconds(exc: urllib.error.HTTPError) -> float | None:
    try:
        value = exc.headers.get("Retry-After") if exc.headers is not None else None
    except Exception:
        value = None
    if value is None:
        return None
    try:
        return max(0.0, float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def _retry_delay(attempt: int, base: float, cap: float, retry_after: float | None) -> float:
    if retry_after is not None:
        return min(cap, retry_after)
    delay = min(cap, base * (2 ** max(0, attempt - 1)))
    return delay * random.uniform(0.7, 1.3)

_LOCK = threading.Lock()
_EMBEDDER: "Any | None" = None
_EMBEDDER_KEY: tuple[Any, ...] | None = None
_EMBEDDER_INJECTED = False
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


class RemoteEmbedder:
    """Hosted Cohere Embed v4 via Pollinations (OpenAI-compatible /embeddings)."""

    model_id = config.EMBEDDING_REMOTE_MODEL
    dim = config.EMBEDDING_REMOTE_DIM

    def __init__(
        self,
        api_key: str,
        base_url: str = config.EMBEDDING_REMOTE_BASE_URL,
        model: str = config.EMBEDDING_REMOTE_MODEL,
        dim: int = config.EMBEDDING_REMOTE_DIM,
        timeout_s: float = 60.0,
        batch_size: int = 64,
    ) -> None:
        key = "".join(ch for ch in str(api_key or "") if ch.isprintable()).strip()
        if not key:
            raise ValueError("Remote embedding model requires an API key")
        self.api_key = key
        self.base_url = str(base_url or config.EMBEDDING_REMOTE_BASE_URL).rstrip("/")
        self.model_id = str(model or config.EMBEDDING_REMOTE_MODEL)
        self.dim = int(dim or config.EMBEDDING_REMOTE_DIM)
        self.timeout_s = float(timeout_s or 60.0)
        self.batch_size = max(1, int(batch_size or 64))

    def _request(self, texts: list[str], input_type: str) -> np.ndarray:
        payload = {
            "model": self.model_id,
            "input": texts,
            "input_type": input_type,
            "dimensions": self.dim,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        last_exc: Exception | None = None
        attempts = 0
        while attempts < 4:
            attempts += 1
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                kind = classify_http_error(exc.code, detail)
                if kind == "billing":
                    raise EmbeddingBillingError(
                        f"embedding API billing error HTTP {exc.code}: {detail}"
                    ) from exc
                if kind == "contention":
                    if attempts >= 4:
                        raise EmbeddingContentionError(
                            f"embedding API contention HTTP {exc.code} after {attempts} attempts: {detail}"
                        ) from exc
                    time.sleep(_retry_delay(attempts, 5.0, 60.0, _retry_after_seconds(exc)))
                    continue
                if kind == "retryable":
                    if attempts >= 4:
                        raise EmbeddingHTTPError(
                            f"embedding API HTTP {exc.code} after {attempts} attempts: {detail}"
                        ) from exc
                    time.sleep(_retry_delay(attempts, 1.5, 30.0, _retry_after_seconds(exc)))
                    continue
                raise EmbeddingHTTPError(f"embedding API HTTP {exc.code}: {detail}") from exc
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempts >= 4:
                    raise EmbeddingHTTPError(
                        f"embedding API request failed after {attempts} attempts: {exc}"
                    ) from exc
                time.sleep(_retry_delay(attempts, 1.5, 30.0, None))
                continue
        else:  # pragma: no cover - loop always breaks or raises
            raise last_exc or EmbeddingHTTPError("embedding API request failed")
        rows = body.get("data") if isinstance(body, dict) else None
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise RuntimeError("embedding API returned an unexpected number of vectors")
        try:
            rows = sorted(rows, key=lambda r: int(r.get("index", 0)))
            vecs = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("embedding API returned malformed vectors") from exc
        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise RuntimeError(
                f"embedding API returned dimension {vecs.shape[1] if vecs.ndim == 2 else 'unknown'}, expected {self.dim}"
            )
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vecs / norms).astype(np.float32)

    def encode(self, texts: list[str] | str, input_type: str = "document") -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        kind = "query" if str(input_type).strip().lower() == "query" else "document"
        chunks: list[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            chunks.append(self._request([str(t) for t in texts[i : i + self.batch_size]], kind))
        return np.vstack(chunks).astype(np.float32)

    def encode_query(self, texts: list[str] | str) -> np.ndarray:
        return self.encode(texts, input_type="query")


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


def build_embedder(cfg: dict[str, Any]) -> Any:
    """Build an embedder from a resolved embedding config."""
    provider = str(cfg.get("provider") or "local").strip().lower()
    if provider == "remote":
        if cfg.get("offline"):
            raise RuntimeError("Remote embedding model is unavailable in offline mode; switch embedding.provider to local")
        if not str(cfg.get("api_key") or "").strip():
            raise RuntimeError(
                "Remote embedding model requires an API key. Set it in TUI Settings or "
                "AESTHEZY_EMBEDDING_API_KEY."
            )
        return RemoteEmbedder(
            api_key=str(cfg.get("api_key") or ""),
            base_url=str(cfg.get("base_url") or config.EMBEDDING_REMOTE_BASE_URL),
            model=str(cfg.get("model") or config.EMBEDDING_REMOTE_MODEL),
            dim=int(cfg.get("dim") or config.EMBEDDING_REMOTE_DIM),
            timeout_s=float(cfg.get("timeout_s") or 60.0),
        )
    return Embedder()


def get_embedder(conn: Any = None) -> Any:
    global _EMBEDDER, _EMBEDDER_KEY, _EMBEDDER_INJECTED
    if _EMBEDDER_INJECTED:
        return _EMBEDDER
    cfg = config.resolve_embedding_config(conn)
    key = (
        cfg.get("provider"),
        cfg.get("model"),
        cfg.get("dim"),
        cfg.get("base_url"),
        cfg.get("api_key"),
        bool(cfg.get("offline")),
    )
    with _LOCK:
        if _EMBEDDER is None or _EMBEDDER_KEY != key:
            _EMBEDDER = build_embedder(cfg)
            _EMBEDDER_KEY = key
        return _EMBEDDER


def set_embedder(embedder: Any) -> None:
    """Test hook: inject a custom embedder (pass None to reset)."""
    global _EMBEDDER, _EMBEDDER_KEY, _EMBEDDER_INJECTED
    _EMBEDDER = embedder
    _EMBEDDER_KEY = None
    _EMBEDDER_INJECTED = embedder is not None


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
