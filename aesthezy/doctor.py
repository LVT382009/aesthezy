"""Environment / model / LLM checks."""
from __future__ import annotations

import platform
import sqlite3
import sys
from pathlib import Path
from typing import Any

from . import config, db, models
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
        except Exception as exc:
            out["errors"].append(f"db error: {exc}")
    else:
        out["warnings"].append("database not found — run: aesthezy init")

    out["models"] = models.list_models()
    blink = next((m for m in out["models"] if m["name"] == "blink"), None)
    if not blink or not blink["present"]:
        out["errors"].append("blink embedding model missing — run: aesthezy models pull blink")
    if not any(m["name"] == "mmarco" and m["present"] for m in out["models"]):
        out["warnings"].append("mmarco reranker missing (optional) — recall works without it")

    if conn is not None:
        llm_cfg = config.resolve_llm_config(conn, offline=offline)
        provider = str(llm_cfg.get("provider") or "openai")
        out["llm"] = {
            "provider": provider,
            "configured": llm_cfg["configured"],
            "enabled": llm_cfg["enabled"],
            "base_url": llm_cfg["base_url"],
            "model": llm_cfg["model"],
            "has_api_key": bool(llm_cfg["api_key"]),
            "required_for_retain": True,
            "max_calls_per_day": llm_cfg["max_calls_per_day"],
            "capy_project_id_set": bool(llm_cfg.get("capy_project_id")),
            "capy_reasoning_mode": llm_cfg.get("capy_reasoning_mode"),
        }
        if not llm_cfg["configured"]:
            out["warnings"].append("LLM provider not configured — retain will error (LLM required for retain)")
        elif offline:
            out["warnings"].append("offline mode: retain disabled, recall of existing DB still works")
        if provider == "capy" and not llm_cfg.get("capy_project_id"):
            out["warnings"].append("Capy projectId not set — retain will error (set llm.capy_project_id or CAPY_PROJECT_ID)")
        client = LLMClient(conn, cfg=llm_cfg) if llm_cfg["enabled"] else None
        if provider == "capy" and llm_cfg["enabled"] and llm_cfg["configured"]:
            try:
                info = client.capy_model_info() if client is not None else {}
                billing = str(info.get("billing") or "")
                out["llm"]["capy_model"] = {
                    "id": info.get("id"),
                    "billing": billing,
                    "free": billing.strip().lower() == "free",
                    "present": True,
                }
            except LLMError as exc:
                out["llm"]["capy_model"] = {"present": False, "error": str(exc)[:200]}
        if ping and llm_cfg["enabled"]:
            try:
                res = client.ping() if client is not None else {}
                out["llm"]["ping"] = {"ok": True, "response": res}
                if provider == "capy":
                    out["llm"]["capy_model"] = {
                        "id": res.get("model"),
                        "billing": res.get("billing"),
                        "free": bool(res.get("free")),
                        "present": True,
                    }
            except LLMError as exc:
                out["llm"]["ping"] = {"ok": False, "error": str(exc)[:300]}
                out["warnings"].append("LLM ping failed: " + str(exc)[:160])
        capy_model = out["llm"].get("capy_model")
        if isinstance(capy_model, dict) and capy_model.get("present") and not capy_model.get("free"):
            out["warnings"].append(
                "Capy model billing is not Free — retain may spend Capy credits"
            )
        conn.close()
    else:
        out["llm"] = {"configured": False, "enabled": False, "required_for_retain": True}

    out["ok"] = len(out["errors"]) == 0
    return out
