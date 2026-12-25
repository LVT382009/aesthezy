"""Model registry: ids, dims, files, sha256, license, local resolution, download/verify."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from . import config

REGISTRY: dict[str, dict[str, Any]] = {
    "blink": {
        "repo_id": "minishlab/blink-multilingual-64M-int8",
        "dim": 256,
        "license": "MIT",
        "role": "embedding (fast, default)",
        "required": True,
        "allow_patterns": ["config.json", "model.safetensors", "tokenizer.json"],
        "files": {
            "config.json": "829feadfefd9a20c0b23995cbc0d946b49c9b52f055580576d9f305facc55280",
            "model.safetensors": "728507cfe6788644c6186c18d883c3804468cd14fa317d938a596c12b34df88d",
            "tokenizer.json": "ef35c27d219591f17dede1e0c14f4c5b9ccf5240faad4b1bb24bcbf51470b97d",
        },
        "env": "AESTHEZY_BLINK_DIR",
    },
    "mmarco": {
        "repo_id": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "dim": None,
        "license": "Apache-2.0",
        "role": "reranker (cross-encoder, optional)",
        "required": False,
        "allow_patterns": ["onnx/model_quint8_avx2.onnx", "tokenizer.json"],
        "files": {
            "model_quint8_avx2.onnx": "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
            "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
        },
        "env": "AESTHEZY_RERANKER_DIR",
    },
    "gte": {
        "repo_id": "Alibaba-NLP/gte-multilingual-reranker-base",
        "dim": None,
        "license": "Apache-2.0",
        "role": "reranker fallback for long docs (optional)",
        "required": False,
        "allow_patterns": ["onnx/model_quantized.onnx", "tokenizer.json"],
        "files": {
            "model_quantized.onnx": "ccf51dba7f8aa9205753761cfaa68c55f741792501463a3bf25d7e5bcdac7c35",
            "tokenizer.json": "d6f76fe13d42f80dcee0cb86a1aeb5f14f8909bb8a8782f7a4a4ad76697ef164",
        },
        "env": "AESTHEZY_GTE_DIR",
    },
    "granite": {
        "repo_id": "ibm-granite/granite-embedding-97m-multilingual-r2",
        "dim": 384,
        "license": "Apache-2.0",
        "role": "embedding deep tier (optional, off by default)",
        "required": False,
        "allow_patterns": ["onnx/model_quint8_avx2.onnx", "tokenizer.json", "config.json"],
        "files": {},
        "env": "AESTHEZY_GRANITE_DIR",
    },
}


def models_root() -> Path:
    return config.aesthezy_home() / "models"


def model_dir(name: str) -> Path:
    entry = REGISTRY[name]
    env = os.environ.get(entry["env"])
    if env:
        return Path(env).expanduser()
    return models_root() / name


def find_file(name: str, filename: str) -> Path | None:
    d = model_dir(name)
    for candidate in (d / filename, d / "onnx" / filename):
        if candidate.exists():
            return candidate
    return None


def model_present(name: str) -> bool:
    entry = REGISTRY[name]
    if not entry["files"]:
        return find_file(name, "model_quint8_avx2.onnx") is not None
    return all(find_file(name, f) is not None for f in entry["files"])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model(name: str) -> dict[str, Any]:
    entry = REGISTRY[name]
    result: dict[str, Any] = {"name": name, "present": model_present(name), "files": {}, "ok": True}
    for filename, expected in entry["files"].items():
        path = find_file(name, filename)
        if path is None:
            result["files"][filename] = {"present": False, "ok": False}
            result["ok"] = False
            continue
        actual = sha256_file(path)
        ok = actual == expected
        result["files"][filename] = {"present": True, "ok": ok, "sha256": actual, "size": path.stat().st_size}
        if not ok:
            result["ok"] = False
    return result


def list_models() -> list[dict[str, Any]]:
    out = []
    for name, entry in REGISTRY.items():
        d = model_dir(name)
        out.append(
            {
                "name": name,
                "repo_id": entry["repo_id"],
                "role": entry["role"],
                "dim": entry["dim"],
                "license": entry["license"],
                "required": entry["required"],
                "present": model_present(name),
                "dir": str(d),
            }
        )
    return out


def pull_model(name: str) -> dict[str, Any]:
    if name not in REGISTRY:
        raise ValueError(f"unknown model: {name}")
    entry = REGISTRY[name]
    target = model_dir(name)
    target.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download  # type: ignore

    snapshot_download(
        repo_id=entry["repo_id"],
        local_dir=str(target),
        allow_patterns=entry["allow_patterns"],
    )
    # Normalize onnx/ subdir files to the model dir root for simple resolution.
    onnx_dir = target / "onnx"
    if onnx_dir.is_dir():
        for f in onnx_dir.iterdir():
            if f.is_file() and not (target / f.name).exists():
                (target / f.name).write_bytes(f.read_bytes())
    return {"name": name, "dir": str(target), "present": model_present(name), "verify": verify_model(name)}
