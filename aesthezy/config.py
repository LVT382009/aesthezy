"""Configuration: AESTHEZY_HOME, settings defaults, secrets (env > config.json)."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

DECISION_BASE_URL = "https://gen.pollinations.ai/v1"
DECISION_MODEL = "respan/span-01-lite"
EMBEDDING_REMOTE_BASE_URL = "https://gen.pollinations.ai/v1"
EMBEDDING_REMOTE_MODEL = "cohere/embed-v4.0"
EMBEDDING_REMOTE_DIM = 256

DEFAULT_CATEGORIES = [
    "coding",
    "preferences",
    "project_context",
    "personal",
    "work",
    "learning",
    "other",
]

DEFAULTS: dict[str, Any] = {
    "schema_version": "4",
    "timezone": "UTC",
    "vector.backend": "sqlite-vec",
    "embedding.provider": "",
    "embedding.fast.model": "minishlab/blink-multilingual-64M-int8",
    "embedding.fast.dim": 256,
    "embedding.deep.model": "ibm-granite/granite-embedding-97m-multilingual-r2",
    "embedding.deep.dim": 384,
    "embedding.remote.api_key": "",
    "embedding.remote.timeout_s": 60,
    "deep_tier.enabled": False,
    "reranker.model": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "reranker.enabled": True,
    "llm.enabled": "auto",
    "llm.base_url": "",
    "llm.model": "",
    "llm.temperature": 0.0,
    "llm.max_output_tokens": 16384,
    "llm.max_input_tokens": 6000,
    "llm.timeout_s": 90,
    "llm.max_calls_per_day": 500,
    "llm.batch_messages": 20,
    "llm.preflight": True,
    "memory.categories": json.dumps(DEFAULT_CATEGORIES),
    "recall.rrf_dense_weight": 0.8,
    "recall.rrf_k": 10,
    "recall.token_budget": 6000,
    "recall.max_untrusted": 2,
    "recall.max_core_items": 10,
    "recall.category_boost": 0.05,
    "recall.decay_lambda": 0.0,
    "recall.rerank_pool": 20,
    "recall.rerank_keep": 5,
    "recall.max_evidence": 0,
    "abstention.tau_dense": 0.31,
    "abstention.tau_rerank": 0.53,
    "decision.enabled": "auto",
    "decision.api_key": "",
    "decision.timeout_s": 30,
    "decision.max_candidates": 8,
    "decision.min_confidence": 0.0,
    "decision.format": "auto",
    "decision.noul_threshold": 0.65,
    "decision.temporal_threshold": 0.65,
    "decision.preference_threshold": 0.05,
    "decision.supporting_floor": 0.05,
    "decision.supporting_rerank_floor": 0.25,
    "dedup.max_distance": 0.15,
    "retain.existing_max_facts": 30,
    "retain.existing_max_summaries": 5,
    "retain.review_updates": False,
    "retain.update_min_confidence": 0.0,
    "redact.email": True,
    "redact.phone": False,
}


def aesthezy_home() -> Path:
    home = os.environ.get("AESTHEZY_HOME")
    if home:
        return Path(home).expanduser()
    return Path.home() / ".aesthezy"


def config_path() -> Path:
    return aesthezy_home() / "config.json"


def load_file_config() -> dict[str, Any]:
    p = config_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_file_config(cfg: dict[str, Any]) -> Path:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    return p


def resolve_timezone_name(conn=None) -> str:
    name = os.environ.get("AESTHEZY_TIMEZONE")
    if not name and conn is not None:
        name = get_setting(conn, "timezone", "UTC")
    if not name:
        name = "UTC"
    return str(name).strip() or "UTC"


def get_timezone(conn=None):
    """Return a tzinfo for the configured IANA timezone; fall back to UTC."""
    from datetime import timezone as _tz
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    name = resolve_timezone_name(conn)
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return _tz.utc


def validate_timezone(name: str) -> str:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    value = str(name or "").strip()
    if not value:
        raise ValueError("timezone must be non-empty")
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"unknown timezone: {value}") from exc
    return value


def is_offline() -> bool:
    return os.environ.get("AESTHEZY_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}


def get_setting(conn, key: str, default: Any = None) -> Any:
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    if row is None:
        if default is not None:
            return default
        return DEFAULTS.get(key)
    raw = row[0]
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return raw


def set_setting(conn, key: str, value: Any) -> None:
    conn.execute(
        "INSERT INTO settings(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, json.dumps(value, ensure_ascii=False)),
    )


def get_categories(conn) -> list[str]:
    cats = get_setting(conn, "memory.categories", DEFAULT_CATEGORIES)
    if isinstance(cats, str):
        try:
            cats = json.loads(cats)
        except ValueError:
            cats = DEFAULT_CATEGORIES
    if not isinstance(cats, list) or not cats:
        cats = list(DEFAULT_CATEGORIES)
    return [str(c) for c in cats]


def resolve_llm_config(conn, offline: bool | None = None) -> dict[str, Any]:
    """Resolve LLM provider config: env > DB settings > config.json."""
    offline = is_offline() if offline is None else offline
    file_cfg = load_file_config()
    file_llm = file_cfg.get("llm") if isinstance(file_cfg.get("llm"), dict) else {}

    base_url = (
        os.environ.get("AESTHEZY_LLM_BASE_URL")
        or get_setting(conn, "llm.base_url", "")
        or file_llm.get("base_url", "")
        or ""
    )
    model = (
        os.environ.get("AESTHEZY_LLM_MODEL")
        or get_setting(conn, "llm.model", "")
        or file_llm.get("model", "")
        or ""
    )
    api_key = (
        os.environ.get("AESTHEZY_LLM_API_KEY")
        or file_llm.get("api_key", "")
        or get_setting(conn, "llm.api_key", "")
        or ""
    )
    api_key = "".join(ch for ch in str(api_key) if ch.isprintable()).strip()
    enabled_setting = get_setting(conn, "llm.enabled", "auto")
    if isinstance(enabled_setting, str):
        enabled = enabled_setting.strip().lower() not in {"0", "false", "no", "off", "disabled"}
    else:
        enabled = bool(enabled_setting)
    configured = bool(str(base_url).strip() and str(model).strip())
    stream_setting = os.environ.get("AESTHEZY_LLM_STREAM")
    if stream_setting is None:
        stream_setting = get_setting(conn, "llm.stream", file_llm.get("stream", True))
    if isinstance(stream_setting, str):
        stream = stream_setting.strip().lower() not in {"0", "false", "no", "off", "disabled"}
    else:
        stream = bool(stream_setting)
    thinking = str(
        os.environ.get("AESTHEZY_LLM_THINKING")
        or get_setting(conn, "llm.thinking", file_llm.get("thinking", "auto"))
        or "auto"
    ).strip().lower()
    return {
        "base_url": str(base_url).strip().rstrip("/"),
        "model": str(model).strip(),
        "api_key": str(api_key).strip(),
        "configured": configured,
        "enabled": bool(configured and enabled and not offline),
        "offline": offline,
        "temperature": float(get_setting(conn, "llm.temperature", 0.0)),
        "max_output_tokens": int(
            os.environ.get("AESTHEZY_LLM_MAX_OUTPUT_TOKENS")
            or get_setting(conn, "llm.max_output_tokens", 16384)
        ),
        "max_input_tokens": int(get_setting(conn, "llm.max_input_tokens", 6000)),
        "stream": stream,
        "thinking": thinking,
        "timeout_s": float(get_setting(conn, "llm.timeout_s", 90)),
        "max_calls_per_day": int(get_setting(conn, "llm.max_calls_per_day", 500)),
        "batch_messages": int(get_setting(conn, "llm.batch_messages", 20)),
    }


def resolve_embedding_config(conn=None, offline: bool | None = None) -> dict[str, Any]:
    """Resolve embedding provider: local blink or hosted Cohere Embed v4 (API key only)."""
    offline = is_offline() if offline is None else offline
    file_cfg = load_file_config()
    file_emb = file_cfg.get("embedding") if isinstance(file_cfg.get("embedding"), dict) else {}

    provider = (
        os.environ.get("AESTHEZY_EMBEDDING_PROVIDER")
        or (get_setting(conn, "embedding.provider", "") if conn is not None else "")
        or file_emb.get("provider", "")
        or "local"
    )
    provider = str(provider).strip().lower()
    if provider in {"api", "remote", "hosted", "pollinations", "cohere"}:
        provider = "remote"
    if provider not in {"local", "remote"}:
        provider = "local"

    api_key = (
        os.environ.get("AESTHEZY_EMBEDDING_API_KEY")
        or file_emb.get("api_key", "")
        or (get_setting(conn, "embedding.remote.api_key", "") if conn is not None else "")
        or ""
    )
    api_key = "".join(ch for ch in str(api_key) if ch.isprintable()).strip()
    timeout_s = float(
        (get_setting(conn, "embedding.remote.timeout_s", 60) if conn is not None else 60)
        or 60
    )
    if provider == "remote":
        model = EMBEDDING_REMOTE_MODEL
        dim = EMBEDDING_REMOTE_DIM
        base_url = EMBEDDING_REMOTE_BASE_URL
        configured = bool(api_key)
        enabled = bool(configured and not offline)
    else:
        model = str(
            (get_setting(conn, "embedding.fast.model", "minishlab/blink-multilingual-64M-int8") if conn is not None else "")
            or "minishlab/blink-multilingual-64M-int8"
        )
        dim = int(
            (get_setting(conn, "embedding.fast.dim", 256) if conn is not None else 256) or 256
        )
        base_url = ""
        configured = True
        enabled = True
    return {
        "provider": provider,
        "model": model,
        "dim": dim,
        "base_url": base_url,
        "api_key": api_key,
        "configured": configured,
        "enabled": enabled,
        "offline": offline,
        "timeout_s": timeout_s,
    }


def resolve_decision_config(conn, offline: bool | None = None) -> dict[str, Any]:
    """Resolve the fixed Pollinations Respan decision model config (only the API key is configurable)."""
    offline = is_offline() if offline is None else offline
    base = resolve_llm_config(conn, offline=offline)
    file_cfg = load_file_config()
    file_dec = file_cfg.get("decision") if isinstance(file_cfg.get("decision"), dict) else {}

    enabled_setting = os.environ.get("AESTHEZY_DECISION_ENABLED") or get_setting(conn, "decision.enabled", "auto")
    if isinstance(enabled_setting, str):
        decision_enabled = enabled_setting.strip().lower() not in {"0", "false", "no", "off", "disabled"}
    else:
        decision_enabled = bool(enabled_setting)

    api_key = (
        os.environ.get("AESTHEZY_DECISION_API_KEY")
        or file_dec.get("api_key", "")
        or get_setting(conn, "decision.api_key", "")
        or base["api_key"]
    )
    api_key = "".join(ch for ch in str(api_key) if ch.isprintable()).strip()
    configured = bool(DECISION_BASE_URL and DECISION_MODEL)
    return {
        "base_url": DECISION_BASE_URL,
        "model": DECISION_MODEL,
        "api_key": str(api_key).strip(),
        "configured": configured,
        "enabled": bool(configured and decision_enabled and not offline and bool(api_key)),
        "offline": offline,
        "temperature": 0.0,
        "max_output_tokens": 1200,
        "max_input_tokens": 6000,
        "timeout_s": float(get_setting(conn, "decision.timeout_s", 30)),
        "max_calls_per_day": int(get_setting(conn, "llm.max_calls_per_day", 500)),
        "batch_messages": 20,
        "max_candidates": int(get_setting(conn, "decision.max_candidates", 8)),
        "min_confidence": float(get_setting(conn, "decision.min_confidence", 0.0)),
        "format": str(get_setting(conn, "decision.format", "auto") or "auto").strip().lower(),
        "noul_threshold": float(get_setting(conn, "decision.noul_threshold", 0.65)),
        "temporal_threshold": float(get_setting(conn, "decision.temporal_threshold", 0.65)),
        "preference_threshold": float(get_setting(conn, "decision.preference_threshold", 0.05)),
        "supporting_floor": float(get_setting(conn, "decision.supporting_floor", 0.05)),
        "supporting_rerank_floor": float(get_setting(conn, "decision.supporting_rerank_floor", 0.25)),
    }


