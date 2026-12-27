"""Environment / model / LLM checks."""
from __future__ import annotations

import platform
import sqlite3
import sys
from pathlib import Path
from typing import Any

from . import config, db, index, models
from .llm import LLMClient, LLMError


def run_doctor(db_path: str | Path, ping: bool = False, offline: bool | None = None) -> dict[str, Any]:
    offline = config.is_offline() if offline is None else offline
    out: dict[str, Any] = {"ok": True, "warnings": [], "errors": []}
    out["python"] = platform.python_version()
    out["sqlite"] = sqlite3.sqlite_version
    out["offline"] = offline

    p = Path(db_path)
    out["db_path"] = str(p)
    out["db_exists"] = p.exists()
    conn = None
    if p.exists():
        try:
            conn = db.connect(p)
            out["sqlite_vec"] = conn.execute("SELECT vec_version()").fetchone()[0]
            out["schema_version"] = config.get_setting(conn, "schema_version", None)
            out["user_version"] = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if out["user_version"] != db.SCHEMA_VERSION:
                out["warnings"].append(
                    f"schema user_version {out['user_version']} != expected {db.SCHEMA_VERSION} — reconnect to migrate"
                )
            out["timezone"] = config.resolve_timezone_name(conn)
            try:
                config.validate_timezone(out["timezone"])
            except ValueError:
                out["warnings"].append(f"invalid timezone setting: {out['timezone']} (falling back to UTC)")
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            out["tables"] = len(tables)
            out["raw_tables_present"] = sorted(t for t in ("events", "chunks") if t in tables)
            if out["raw_tables_present"]:
                out["errors"].append("raw text tables present: " + ", ".join(out["raw_tables_present"]))
            out["counts"] = {
                "sources": conn.execute("SELECT count(*) FROM sources").fetchone()[0],
                "summaries": conn.execute("SELECT count(*) FROM summaries").fetchone()[0],
                "facts": conn.execute("SELECT count(*) FROM facts").fetchone()[0],
                "entities": conn.execute("SELECT count(*) FROM entities").fetchone()[0],
            }
            if "pending_reviews" in tables:
                out["counts"]["pending_reviews"] = conn.execute(
                    "SELECT count(*) FROM pending_reviews WHERE status='pending'"
                ).fetchone()[0]
                if out["counts"]["pending_reviews"]:
                    out["warnings"].append(
                        f"{out['counts']['pending_reviews']} pending review item(s) — run: aesthezy review list"
                    )
        except Exception as exc:
            out["errors"].append(f"db error: {exc}")
    else:
        out["warnings"].append("database not found — run: aesthezy init")

    out["models"] = models.list_models()
    blink = next((m for m in out["models"] if m["name"] == "blink"), None)
    if not any(m["name"] == "mmarco" and m["present"] for m in out["models"]):
        out["warnings"].append("mmarco reranker missing (optional) — recall works without it")

    if conn is not None:
        emb_cfg = config.resolve_embedding_config(conn, offline=offline)
        out["embedding"] = {
            "provider": emb_cfg["provider"],
            "model": emb_cfg["model"],
            "dim": emb_cfg["dim"],
            "base_url": emb_cfg["base_url"],
            "has_api_key": bool(emb_cfg["api_key"]),
            "enabled": emb_cfg["enabled"],
        }
        if emb_cfg["provider"] == "local":
            if not blink or not blink["present"]:
                out["errors"].append("blink embedding model missing — run: aesthezy models pull blink")
        elif not emb_cfg["api_key"]:
            out["errors"].append("remote embedding model requires an API key — set it in TUI Settings or AESTHEZY_EMBEDDING_API_KEY")
        if emb_cfg["provider"] == "remote" and offline:
            out["warnings"].append("offline mode: remote embedding provider unavailable; switch embedding.provider to local")
        try:
            active = index.active_model(conn)
            vec_model, vec_source = index.vec_index_model(conn)
            vc = index.counts(conn)
            vec_total = int(vc.get("vec_facts_fast", 0)) + int(vc.get("vec_summaries_fast", 0))
            if active and active != emb_cfg["model"]:
                out["warnings"].append(
                    f"active embeddings use {active}, current embedding model is {emb_cfg['model']} — run: aesthezy reindex --reembed"
                )
            if vec_model and vec_model != emb_cfg["model"]:
                out["warnings"].append(
                    f"vector index was built with {vec_model}, current embedding model is {emb_cfg['model']} — run: aesthezy reindex --reembed"
                )
            if vec_model and active and vec_model != active:
                out["warnings"].append(
                    f"vector index model {vec_model} differs from active embeddings {active} — run: aesthezy reindex --reembed"
                )
            if vec_source == "unknown" and vec_total > 0:
                out["warnings"].append(
                    "vector index model is unknown (mixed or legacy) — run: aesthezy reindex --reembed"
                )
        except Exception:
            pass
        llm_cfg = config.resolve_llm_config(conn, offline=offline)
        out["llm"] = {
            "configured": llm_cfg["configured"],
            "enabled": llm_cfg["enabled"],
            "base_url": llm_cfg["base_url"],
            "model": llm_cfg["model"],
            "has_api_key": bool(llm_cfg["api_key"]),
            "required_for_retain": True,
            "stream": llm_cfg.get("stream", True),
            "thinking": llm_cfg.get("thinking", "auto"),
            "max_calls_per_day": llm_cfg["max_calls_per_day"],
        }
        out["retain"] = {
            "review_updates": bool(config.get_setting(conn, "retain.review_updates", False)),
            "update_min_confidence": float(config.get_setting(conn, "retain.update_min_confidence", 0.0)),
        }
        if bool(config.get_setting(conn, "deep_tier.enabled", False)):
            out["warnings"].append("deep_tier.enabled is reserved and not wired into recall; using blink only")
        if not llm_cfg["configured"]:
            out["warnings"].append("LLM provider not configured — retain will error (LLM required for retain)")
        elif offline:
            out["warnings"].append("offline mode: retain disabled, recall of existing DB still works")
        if ping and llm_cfg["enabled"]:
            try:
                client = LLMClient(conn, cfg=llm_cfg)
                res = client.ping()
                out["llm"]["ping"] = {"ok": True, "response": res}
            except LLMError as exc:
                out["llm"]["ping"] = {"ok": False, "error": str(exc)[:300]}
                out["warnings"].append("LLM ping failed: " + str(exc)[:160])
        decision_cfg = config.resolve_decision_config(conn, offline=offline)
        out["decision"] = {
            "enabled": decision_cfg["enabled"],
            "model": decision_cfg["model"],
            "base_url": decision_cfg["base_url"],
            "has_api_key": bool(decision_cfg["api_key"]),
            "max_candidates": decision_cfg["max_candidates"],
            "min_confidence": decision_cfg["min_confidence"],
        }
        conn.close()
    else:
        emb_cfg = config.resolve_embedding_config(None, offline=offline)
        out["embedding"] = {
            "provider": emb_cfg["provider"],
            "model": emb_cfg["model"],
            "dim": emb_cfg["dim"],
            "base_url": emb_cfg["base_url"],
            "has_api_key": bool(emb_cfg["api_key"]),
            "enabled": emb_cfg["enabled"],
        }
        if emb_cfg["provider"] == "local" and (not blink or not blink["present"]):
            out["errors"].append("blink embedding model missing — run: aesthezy models pull blink")
        out["llm"] = {"configured": False, "enabled": False, "required_for_retain": True}

    out["ok"] = len(out["errors"]) == 0
    return out
