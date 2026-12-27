"""Aesthezy CLI — JSON output by default (agent-friendly), --human for readable text."""
from __future__ import annotations

import argparse
import getpass
import json
import re
import sys
from pathlib import Path
from typing import Any

from . import __version__, config, db, doctor, forget as forget_mod, index, maintenance, models, recall as recall_mod, trust, undo as undo_mod
from .llm import LLMClient, LLMError
from .retain import RetainError, ingest_file, retain


def _emit(obj: Any, human: bool = False, text: str | None = None) -> None:
    if human and text is not None:
        print(text)
    else:
        print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _fail(msg: str, code: int = 1) -> int:
    print(json.dumps({"error": msg}, ensure_ascii=False), file=sys.stderr)
    return code


def _parse_id(value: str) -> tuple[str | None, int | None]:
    v = str(value).strip().lower()
    if v.startswith("fact:"):
        return "fact", int(v.split(":", 1)[1])
    if v.startswith("summary:"):
        return "summary", int(v.split(":", 1)[1])
    return None, int(v)


def _open(args: argparse.Namespace):
    path = db.db_path_from_arg(args.db)
    if not path.exists():
        raise FileNotFoundError(f"database not found: {path} — run: aesthezy init")
    return db.connect(path), path


def cmd_init(args: argparse.Namespace) -> int:
    path = db.db_path_from_arg(args.db)
    conn = db.init_db(path)
    conn.close()
    cfg = config.load_file_config()
    llm_cfg = dict(cfg.get("llm") or {}) if isinstance(cfg.get("llm"), dict) else {}
    interactive = not args.no_input and sys.stdin.isatty()
    if args.llm_base_url is not None:
        llm_cfg["base_url"] = args.llm_base_url
    elif interactive:
        val = input(f"LLM base_url (OpenAI-compatible) [{llm_cfg.get('base_url', '')}]: ").strip()
        if val:
            llm_cfg["base_url"] = val
    if args.llm_model is not None:
        llm_cfg["model"] = args.llm_model
    elif interactive:
        val = input(f"LLM model id [{llm_cfg.get('model', '')}]: ").strip()
        if val:
            llm_cfg["model"] = val
    if args.llm_api_key is not None:
        llm_cfg["api_key"] = args.llm_api_key
    elif interactive:
        cur = "set" if llm_cfg.get("api_key") else "empty"
        val = getpass.getpass(f"LLM API key (current: {cur}; Enter to keep): ").strip()
        if val:
            llm_cfg["api_key"] = val
    if llm_cfg:
        cfg["llm"] = llm_cfg
    config.save_file_config(cfg)
    out = {
        "db": str(path),
        "config_path": str(config.config_path()),
        "llm_configured": bool(llm_cfg.get("base_url") and llm_cfg.get("model")),
        "categories": config.DEFAULT_CATEGORIES,
    }
    _emit(out, args.human, f"Initialized {path}\nConfig: {config.config_path()}\nLLM configured: {out['llm_configured']} (required for retain)")
    return 0


def cmd_retain(args: argparse.Namespace) -> int:
    conn, _ = _open(args)
    try:
        preflight = not getattr(args, "no_preflight", False)
        if args.file:
            res = ingest_file(
                conn,
                args.file,
                bank_id=args.bank,
                offline=args.offline or None,
                preflight=preflight,
                continue_on_error=bool(getattr(args, "continue_on_error", False)),
            )
        else:
            text = args.text
            if text is None:
                text = sys.stdin.read()
            if not text.strip():
                return _fail("no text provided")
            defaults = {
                "actor": args.actor,
                "kind": args.kind,
                "trust": args.trust,
                "session_id": args.session,
                "ts": args.ts,
            }
            res = retain(conn, text, bank_id=args.bank, offline=args.offline or None, defaults=defaults, preflight=preflight)
        _emit(res, args.human, json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except (RetainError, LLMError) as exc:
        return _fail(str(exc))
    finally:
        conn.close()


def cmd_recall(args: argparse.Namespace) -> int:
    conn, _ = _open(args)
    try:
        tz = config.get_timezone(conn)
        as_of = None
        if args.as_of:
            date_only = bool(re.fullmatch(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", str(args.as_of).strip()))
            parsed_as_of = db.parse_ts(args.as_of, tz=tz)
            as_of = db.day_end(parsed_as_of, tz=tz) if date_only and not getattr(args, "as_of_exact", False) else parsed_as_of
        now = db.parse_ts(args.now, tz=tz) if getattr(args, "now", None) else None
        res = recall_mod.recall(
            conn,
            args.query,
            bank_id=args.bank,
            k=args.k,
            category=args.category,
            as_of=as_of,
            now=now,
            include_quarantined=args.include_quarantined,
            use_core=not args.no_core,
            use_rerank=not args.no_rerank,
            token_budget=args.token_budget,
            offline=args.offline or None,
            use_decision=False if args.no_decision else None,
            abstain_gate=not getattr(args, "no_abstain", False),
        )
        _emit(res, args.human, res.get("text") or f"[abstain] {res.get('reason')}")
        return 0
    except Exception as exc:
        return _fail(str(exc))
    finally:
        conn.close()


def cmd_forget(args: argparse.Namespace) -> int:
    conn, path = _open(args)
    try:
        fact_id = summary_id = None
        if args.id:
            kind, oid = _parse_id(args.id)
            if kind == "fact":
                fact_id = oid
            elif kind == "summary":
                summary_id = oid
            else:
                if conn.execute("SELECT 1 FROM facts WHERE id=?", (oid,)).fetchone():
                    fact_id = oid
                elif conn.execute("SELECT 1 FROM summaries WHERE id=?", (oid,)).fetchone():
                    summary_id = oid
                else:
                    return _fail(f"no fact or summary with id {oid}")
        res = forget_mod.forget(
            conn,
            path,
            bank_id=args.bank,
            fact_id=fact_id,
            summary_id=summary_id,
            entity=args.entity,
            query=args.query,
            session=args.session,
            source_hash=args.source_hash,
            before=db.parse_ts(args.before, tz=config.get_timezone(conn)) if args.before else None,
            after=db.parse_ts(args.after, tz=config.get_timezone(conn)) if args.after else None,
            reason=args.reason,
            verify=not args.no_verify,
            dry_run=bool(getattr(args, "dry_run", False)),
        )
        _emit(res, args.human, json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        return _fail(str(exc))
    finally:
        conn.close()


def cmd_verify(args: argparse.Namespace) -> int:
    conn, path = _open(args)
    try:
        if args.forget:
            kind, oid = _parse_id(args.forget)
            rows = conn.execute(
                "SELECT target_type, target_id, content_hash FROM tombstones WHERE target_type=? AND target_id=? ORDER BY id DESC",
                (kind or "fact", str(oid)),
            ).fetchall()
            if not rows and kind is None:
                rows = conn.execute(
                    "SELECT target_type, target_id, content_hash FROM tombstones WHERE target_id=? ORDER BY id DESC", (str(oid),)
                ).fetchall()
            if not rows:
                return _fail(f"no tombstone for {args.forget}")
            hashes = [r["content_hash"] for r in rows if r["content_hash"]]
            fact_ids = {int(r["target_id"]) for r in rows if r["target_type"] == "fact"}
            summary_ids = {int(r["target_id"]) for r in rows if r["target_type"] == "summary"}
            res = forget_mod.verify_forget(conn, path, hashes=hashes, fact_ids=fact_ids, summary_ids=summary_ids)
            res["tombstones"] = [dict(r) for r in rows]
            _emit(res, args.human, json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res["clean"] else 2
        # Integrity check.
        out: dict[str, Any] = {"db": str(path), "ok": True, "issues": []}
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for t in ("events", "chunks"):
            if t in tables:
                out["issues"].append(f"raw table present: {t}")
        try:
            conn.execute("INSERT INTO fts_facts(fts_facts) VALUES('integrity-check')")
            conn.execute("INSERT INTO fts_summaries(fts_summaries) VALUES('integrity-check')")
        except Exception as exc:
            out["issues"].append(f"fts integrity: {exc}")
        out["counts"] = {
            "facts": conn.execute("SELECT count(*) FROM facts").fetchone()[0],
            "summaries": conn.execute("SELECT count(*) FROM summaries").fetchone()[0],
            "sources": conn.execute("SELECT count(*) FROM sources").fetchone()[0],
            "embeddings": conn.execute("SELECT count(*) FROM embeddings").fetchone()[0],
            "vec": index.counts(conn),
        }
        out["ok"] = not out["issues"]
        _emit(out, args.human, json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out["ok"] else 2
    except Exception as exc:
        return _fail(str(exc))
    finally:
        conn.close()


def cmd_review(args: argparse.Namespace) -> int:
    conn, _ = _open(args)
    try:
        if args.action == "list":
            items = trust.review_list(conn, args.bank)
            _emit({"items": items, "count": len(items)}, args.human, json.dumps(items, ensure_ascii=False, indent=2))
            return 0
        if not args.type or args.id is None:
            return _fail("review approve/reject requires <type> <id>")
        with conn:
            if args.action == "approve":
                res = trust.review_approve(conn, args.type, args.id)
            else:
                res = trust.review_reject(conn, args.type, args.id)
        _emit(res, args.human, json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        return _fail(str(exc))
    finally:
        conn.close()


def cmd_pin(args: argparse.Namespace, pinned: bool) -> int:
    conn, _ = _open(args)
    try:
        res = recall_mod.pin(conn, args.id, pinned=pinned)
        _emit(res, args.human, json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        return _fail(str(exc))
    finally:
        conn.close()


def cmd_models(args: argparse.Namespace) -> int:
    try:
        if args.action == "list":
            res = {"models": models.list_models()}
        elif args.action == "pull":
            if not args.name:
                return _fail("models pull requires a model name")
            res = models.pull_model(args.name)
        elif args.action == "verify":
            names = [args.name] if args.name else list(models.REGISTRY)
            res = {"results": [models.verify_model(n) for n in names]}
            res["ok"] = all(r["ok"] for r in res["results"])
        else:
            return _fail("unknown models action")
        _emit(res, args.human, json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        return _fail(str(exc))


def cmd_audit(args: argparse.Namespace) -> int:
    conn, _ = _open(args)
    try:
        if args.action_filter:
            rows = conn.execute(
                "SELECT * FROM audit_log WHERE action=? ORDER BY id DESC LIMIT ?", (args.action_filter, args.limit)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (args.limit,)).fetchall()
        items = [dict(r) for r in rows]
        _emit({"items": items, "count": len(items)}, args.human, json.dumps(items, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        return _fail(str(exc))
    finally:
        conn.close()


def _is_secret_key(key: str) -> bool:
    k = str(key or "").strip().lower().replace("-", "_")
    if not k:
        return False
    last = k.split(".")[-1]
    if last in {"api_key", "secret", "password", "access_token", "auth_token", "bearer"}:
        return True
    if last.endswith(("_key", "_secret", "_password", "_token")):
        return True
    return any(part in k for part in ("api_key", "secret", "password"))


def cmd_config(args: argparse.Namespace) -> int:
    conn, _ = _open(args)
    try:
        action = args.action
        if action == "list":
            out: dict[str, Any] = {}
            for row in conn.execute("SELECT key, value FROM settings ORDER BY key"):
                try:
                    value = json.loads(row["value"])
                except (TypeError, ValueError):
                    value = row["value"]
                out[row["key"]] = "<redacted>" if _is_secret_key(row["key"]) else value
            _emit(out, args.human, json.dumps(out, ensure_ascii=False, indent=2))
            return 0
        key = args.key
        if not key:
            return _fail("config requires a key")
        if action == "get":
            row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
            if row is None:
                if key not in config.DEFAULTS:
                    return _fail(f"unknown setting: {key}")
                value = config.DEFAULTS[key]
            else:
                try:
                    value = json.loads(row["value"])
                except (TypeError, ValueError):
                    value = row["value"]
            if _is_secret_key(key):
                out = {"key": key, "value": "<redacted>", "has_value": bool(value)}
                _emit(out, args.human, f"{key} = <redacted>")
            else:
                out = {"key": key, "value": value}
                _emit(out, args.human, f"{key} = {value}")
            return 0
        if action == "set":
            if args.value is None:
                return _fail("config set requires a value")
            raw = args.value
            try:
                value = json.loads(raw)
            except ValueError:
                value = raw
            if key == "timezone":
                value = config.validate_timezone(str(value))
            config.set_setting(conn, key, value)
            conn.commit()
            if _is_secret_key(key):
                out = {"key": key, "value": "<redacted>", "has_value": bool(value)}
                _emit(out, args.human, f"{key} = <redacted>")
            else:
                out = {"key": key, "value": value}
                _emit(out, args.human, f"{key} = {value}")
            return 0
        return _fail(f"unknown config action: {action}")
    except Exception as exc:
        return _fail(str(exc))
    finally:
        conn.close()


def cmd_reindex(args: argparse.Namespace) -> int:
    conn, _ = _open(args)
    try:
        with conn:
            if getattr(args, "reembed", False):
                res = index.reembed(conn)
                model_id = str(res.get("model") or "")
            else:
                model_id = str(args.model or index.active_model(conn) or config.DEFAULTS["embedding.fast.model"])
                res = index.rebuild(conn, model_id=model_id)
            facts_total = int(conn.execute("SELECT count(*) FROM facts").fetchone()[0])
            summaries_total = int(conn.execute("SELECT count(*) FROM summaries").fetchone()[0])
            if facts_total + summaries_total > 0:
                cov = index.embedding_coverage(conn, model_id).get(model_id) or {}
                vc = index.counts(conn)
                if not cov.get("full") or int(vc["vec_facts_fast"]) < facts_total or int(vc["vec_summaries_fast"]) < summaries_total:
                    raise RuntimeError(
                        f"no/partial embeddings for model {model_id} "
                        f"({cov.get('facts', 0)}/{facts_total} facts, {cov.get('summaries', 0)}/{summaries_total} summaries); "
                        "run: aesthezy reindex --reembed"
                    )
        _emit(res, args.human, json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        return _fail(str(exc))
    finally:
        conn.close()


def cmd_cleanup(args: argparse.Namespace) -> int:
    conn, _ = _open(args)
    try:
        res = maintenance.cleanup(
            conn,
            audit_days=args.audit_days,
            cache_days=args.cache_days,
            tombstone_days=args.tombstone_days,
            revision_days=args.revision_days,
            pending_days=args.pending_days,
            vacuum=bool(args.vacuum),
        )
        _emit(res, args.human, json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        return _fail(str(exc))
    finally:
        conn.close()


def cmd_undo(args: argparse.Namespace) -> int:
    conn, _ = _open(args)
    try:
        res = undo_mod.undo_last(conn, bank_id=args.bank)
        _emit(res, args.human, json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        return _fail(str(exc))
    finally:
        conn.close()


def cmd_doctor(args: argparse.Namespace) -> int:
    path = db.db_path_from_arg(args.db)
    res = doctor.run_doctor(path, ping=args.ping, offline=args.offline or None)
    _emit(res, args.human, json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


def cmd_tui(args: argparse.Namespace) -> int:
    try:
        from .tui import run_tui
    except ImportError as exc:
        return _fail(f"TUI requires textual: {exc}. Install with: pip install 'textual>=0.80'")
    path = db.db_path_from_arg(args.db)
    return run_tui(path, force_setup=bool(getattr(args, "setup", False)), offline=bool(args.offline))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aesthezy", description="Local-first, single-file agent memory.")
    p.add_argument("--version", action="version", version=f"aesthezy {__version__}")
    p.add_argument("--db", default=None, help="path to the SQLite database (default: ./aesthezy.db)")
    p.add_argument("--offline", action="store_true", help="disable LLM (retain errors; recall works)")
    p.add_argument("--human", action="store_true", help="human-readable output instead of JSON")
    sub = p.add_subparsers(dest="cmd")

    s = sub.add_parser("init", help="create the database and configure the LLM endpoint")
    s.add_argument("--llm-base-url", default=None)
    s.add_argument("--llm-model", default=None)
    s.add_argument("--llm-api-key", default=None)
    s.add_argument("--no-input", action="store_true")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("retain", help="redact -> LLM summarize/categorize/extract -> store")
    s.add_argument("text", nargs="?")
    s.add_argument("--file", default=None, help="JSONL file to ingest")
    s.add_argument("--bank", default="default")
    s.add_argument("--session", default=None)
    s.add_argument("--actor", default=None)
    s.add_argument("--kind", default=None)
    s.add_argument("--trust", default=None)
    s.add_argument("--ts", default=None)
    s.add_argument("--no-preflight", action="store_true", help="skip the LLM ping check before retain")
    s.add_argument("--continue-on-error", action="store_true", help="keep ingesting sessions after a session fails")
    s.set_defaults(func=cmd_retain)

    s = sub.add_parser("ingest", help="batch ingest a JSONL file")
    s.add_argument("file")
    s.add_argument("--bank", default="default")
    s.add_argument("--no-preflight", action="store_true", help="skip the LLM ping check before ingest")
    s.add_argument("--continue-on-error", action="store_true", help="keep ingesting sessions after a session fails")
    s.set_defaults(func=cmd_retain, text=None)

    s = sub.add_parser("recall", help="hybrid recall -> cited evidence packet")
    s.add_argument("query")
    s.add_argument("--bank", default="default")
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--category", default=None)
    s.add_argument("--as-of", default=None)
    s.add_argument("--as-of-exact", action="store_true", help="treat --as-of date as exact midnight instead of inclusive day end")
    s.add_argument("--now", default=None, help="override current time for relative time hints")
    s.add_argument("--no-core", action="store_true")
    s.add_argument("--no-rerank", action="store_true")
    s.add_argument("--no-decision", action="store_true", help="skip the decision model (threshold-only abstention)")
    s.add_argument("--no-abstain", action="store_true", help="return top evidence even below abstention threshold")
    s.add_argument("--include-quarantined", action="store_true")
    s.add_argument("--token-budget", type=int, default=None)
    s.set_defaults(func=cmd_recall)

    s = sub.add_parser("forget", help="hard delete + physical purge + verify")
    s.add_argument("--id", default=None, help="fact:12, summary:3, or plain id")
    s.add_argument("--entity", default=None)
    s.add_argument("--query", default=None)
    s.add_argument("--session", default=None)
    s.add_argument("--source-hash", default=None)
    s.add_argument("--before", default=None)
    s.add_argument("--after", default=None)
    s.add_argument("--reason", default=None)
    s.add_argument("--verify", action="store_true", default=True, help="verify byte-level after forget (default)")
    s.add_argument("--no-verify", action="store_true")
    s.add_argument("--dry-run", action="store_true", help="show what would be deleted without deleting")
    s.add_argument("--bank", default="default")
    s.set_defaults(func=cmd_forget)

    s = sub.add_parser("verify", help="verify a tombstone (byte-level) or DB integrity")
    s.add_argument("--forget", default=None, help="fact:12 / summary:3 / 12")
    s.set_defaults(func=cmd_verify)

    s = sub.add_parser("review", help="quarantine review queue")
    s.add_argument("action", choices=["list", "approve", "reject"])
    s.add_argument("type", nargs="?", choices=["fact", "summary"])
    s.add_argument("id", nargs="?", type=int)
    s.add_argument("--bank", default="default")
    s.set_defaults(func=cmd_review)

    s = sub.add_parser("pin", help="pin a trusted fact into core memory")
    s.add_argument("id", type=int)
    s.set_defaults(func=lambda a: cmd_pin(a, True))

    s = sub.add_parser("unpin", help="unpin a fact from core memory")
    s.add_argument("id", type=int)
    s.set_defaults(func=lambda a: cmd_pin(a, False))

    s = sub.add_parser("models", help="model registry: list / pull / verify")
    s.add_argument("action", choices=["list", "pull", "verify"])
    s.add_argument("name", nargs="?")
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("audit", help="show audit log")
    s.add_argument("--limit", type=int, default=50)
    s.add_argument("--action", dest="action_filter", default=None)
    s.set_defaults(func=cmd_audit)

    s = sub.add_parser("config", help="read or update settings")
    s.add_argument("action", choices=["list", "get", "set"])
    s.add_argument("key", nargs="?")
    s.add_argument("value", nargs="?")
    s.set_defaults(func=cmd_config)

    s = sub.add_parser("reindex", help="rebuild the vector index from embeddings")
    s.add_argument("--model", default=None, help="embedding model id (default: all)")
    s.add_argument("--reembed", action="store_true", help="re-encode all facts/summaries with the active embedding model")
    s.set_defaults(func=cmd_reindex)

    s = sub.add_parser("cleanup", help="prune old audit/cache/tombstones")
    s.add_argument("--audit-days", type=int, default=90)
    s.add_argument("--cache-days", type=int, default=30)
    s.add_argument("--tombstone-days", type=int, default=90)
    s.add_argument("--revision-days", type=int, default=90)
    s.add_argument("--pending-days", type=int, default=90)
    s.add_argument("--vacuum", action="store_true")
    s.set_defaults(func=cmd_cleanup)

    s = sub.add_parser("undo", help="undo the last retain operation")
    s.add_argument("--bank", default="default")
    s.set_defaults(func=cmd_undo)

    s = sub.add_parser("doctor", help="environment / model / LLM checks")
    s.add_argument("--ping", action="store_true")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("tui", help="guided terminal UI (no commands needed)")
    s.add_argument("--setup", action="store_true", help="open the setup wizard even if config exists")
    s.set_defaults(func=cmd_tui)
    return p


def _normalize_argv(argv: list[str]) -> list[str]:
    """Allow global flags (--db/--offline/--human) anywhere on the command line."""
    global_flags: list[str] = []
    rest: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--human", "--offline"):
            global_flags.append(a)
        elif a == "--db" and i + 1 < len(argv):
            global_flags.extend([a, argv[i + 1]])
            i += 1
        elif a.startswith("--db="):
            global_flags.append(a)
        else:
            rest.append(a)
        i += 1
    return global_flags + rest


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = build_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_normalize_argv(raw))
    if getattr(args, "cmd", None) is None:
        args = parser.parse_args(_normalize_argv(raw + ["tui"]))
    try:
        return int(args.func(args))
    except FileNotFoundError as exc:
        return _fail(str(exc))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
