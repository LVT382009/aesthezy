"""SQLite connection, schema init, audit helpers."""
from __future__ import annotations

import calendar
import json
import math
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

from . import config

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SCHEMA_VERSION = 4


def now_ts() -> int:
    return int(time.time())


def _coerce_tz(tz: Any) -> tzinfo:
    if tz is None:
        return timezone.utc
    if isinstance(tz, tzinfo):
        return tz
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    try:
        return ZoneInfo(str(tz))
    except (ZoneInfoNotFoundError, ValueError):
        return timezone.utc


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9, "october": 10, "oct": 10,
    "november": 11, "nov": 11, "december": 12, "dec": 12,
}


def _to_local(ts: int | float, tz: Any = None) -> datetime:
    zone = _coerce_tz(tz)
    return (_EPOCH + timedelta(seconds=int(ts))).astimezone(zone)


def day_start(ts: int | float, tz: Any = None) -> int:
    zone = _coerce_tz(tz)
    dt = _to_local(ts, zone)
    return int((datetime(dt.year, dt.month, dt.day, tzinfo=zone) - _EPOCH).total_seconds())


def day_end(ts: int | float, tz: Any = None) -> int:
    zone = _coerce_tz(tz)
    dt = _to_local(ts, zone)
    return int((datetime(dt.year, dt.month, dt.day, tzinfo=zone) + timedelta(days=1) - _EPOCH).total_seconds())


def _parse_ts_optional(value: Any, tz: Any = None) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        if not math.isfinite(v):
            return None
        if v > 1e12:
            v = v / 1000.0
        return int(v)
    s = str(value).strip()
    if not s:
        return None
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        v = float(s)
        if v > 1e12:
            v = v / 1000.0
        return int(v)
    zone = _coerce_tz(tz)
    # LongMemEval: "2023/05/20 (Sat) 02:21" or "2023/05/20 (Sat) 02:21:00"
    m = re.match(r"^(\d{4})/(\d{1,2})/(\d{1,2})(?:\s*\([^)]*\))?(?:\s+(\d{1,2}):(\d{2})(?::(\d{2}))?)?$", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hh = int(m.group(4) or 0)
        mm = int(m.group(5) or 0)
        ss = int(m.group(6) or 0)
        try:
            return int(datetime(y, mo, d, hh, mm, ss, tzinfo=zone).timestamp())
        except ValueError:
            return None
    # Month-year forms: YYYY-MM, YYYY/MM, Month YYYY.
    m = re.fullmatch(r"(\d{4})[-/](\d{1,2})", s)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return int(datetime(y, mo, 1, tzinfo=zone).timestamp())
        return None
    m = re.fullmatch(r"([A-Za-z]+)\s+(\d{4})", s)
    if m and m.group(1).lower() in _MONTHS:
        return int(datetime(int(m.group(2)), _MONTHS[m.group(1).lower()], 1, tzinfo=zone).timestamp())
    iso = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=zone)
        return int(dt.timestamp())
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M", "%Y/%m/%d"):
        try:
            dt = datetime.strptime(s, fmt).replace(tzinfo=zone)
            return int(dt.timestamp())
        except ValueError:
            continue
    return None


def parse_ts(value: Any, default: int | None = None, tz: Any = None) -> int:
    """Parse epoch seconds/ms, ISO strings, or LongMemEval-style timestamps.

    Naive timestamps are interpreted in the configured timezone (default UTC).
    Invalid values fall back to ``default`` (or now when default is None).
    """
    parsed = _parse_ts_optional(value, tz=tz)
    if parsed is not None:
        return parsed
    return now_ts() if default is None else default


def parse_ts_strict(value: Any, tz: Any = None) -> int | None:
    """Parse a timestamp, returning None for missing or invalid values."""
    return _parse_ts_optional(value, tz=tz)


def fmt_ts(ts: int | None, tz: Any = None) -> str:
    if ts is None:
        return ""
    zone = _coerce_tz(tz)
    dt = _to_local(int(ts), zone)
    label = "UTC" if zone is timezone.utc else (zone.tzname(dt) or str(zone))
    return dt.strftime(f"%Y-%m-%d %H:%M {label}")


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def migrate(conn: sqlite3.Connection) -> None:
    if not _table_exists(conn, "settings"):
        return
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if version >= SCHEMA_VERSION:
        return
    if version < 1:
        version = 1
    if version < 2:
        conn.execute("DROP INDEX IF EXISTS idx_sources_bank_hash")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_sources_bank_hash "
            "ON sources(bank_id, content_hash, COALESCE(session_id,''), COALESCE(actor,''))"
        )
        conn.execute("DROP TRIGGER IF EXISTS facts_au")
        conn.execute(
            "CREATE TRIGGER facts_au AFTER UPDATE OF text ON facts BEGIN "
            "INSERT INTO fts_facts(fts_facts, rowid, text) VALUES ('delete', old.id, old.text); "
            "INSERT INTO fts_facts(rowid, text) VALUES (new.id, new.text); END"
        )
        conn.execute("DROP TRIGGER IF EXISTS summaries_au")
        conn.execute(
            "CREATE TRIGGER summaries_au AFTER UPDATE OF text ON summaries BEGIN "
            "INSERT INTO fts_summaries(fts_summaries, rowid, text) VALUES ('delete', old.id, old.text); "
            "INSERT INTO fts_summaries(rowid, text) VALUES (new.id, new.text); END"
        )
    if version < 3:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS retain_ops ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, bank_id TEXT NOT NULL, ts INTEGER NOT NULL, "
            "undone INTEGER NOT NULL DEFAULT 0, detail TEXT NOT NULL DEFAULT '{}')"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_retain_ops_bank_ts ON retain_ops(bank_id, ts)")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS fact_revisions ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, fact_id INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE, "
            "op_id INTEGER, text TEXT NOT NULL, content_hash TEXT NOT NULL, mentioned_at INTEGER, confidence REAL, "
            "source_ids TEXT NOT NULL DEFAULT '[]', trust TEXT, model TEXT, replaced_at INTEGER NOT NULL)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_fact_revisions_fact ON fact_revisions(fact_id)")
    if version < 4:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS pending_reviews ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, bank_id TEXT NOT NULL, "
            "fact_id INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE, "
            "summary_id INTEGER REFERENCES summaries(id) ON DELETE CASCADE, "
            "old_fact_id INTEGER REFERENCES facts(id) ON DELETE SET NULL, "
            "fact_trust TEXT NOT NULL DEFAULT 'trusted', summary_trust TEXT NOT NULL DEFAULT 'trusted', "
            "reason TEXT NOT NULL DEFAULT 'review_updates', created_at INTEGER NOT NULL, resolved_at INTEGER, "
            "status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','approved','rejected')))"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_pending_reviews_fact ON pending_reviews(fact_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_pending_reviews_summary ON pending_reviews(summary_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_pending_reviews_status ON pending_reviews(bank_id, status)")
    if version < SCHEMA_VERSION:
        conn.execute(
            "INSERT INTO settings(key, value) VALUES ('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (json.dumps(str(SCHEMA_VERSION)),),
        )
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.commit()


def connect(path: str | Path, load_vec: bool = True) -> sqlite3.Connection:
    p = Path(path)
    if str(p) != ":memory:":
        p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA secure_delete=ON")
    if load_vec:
        try:
            import sqlite_vec  # type: ignore

            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "sqlite-vec could not be loaded. Install it with: pip install sqlite-vec==0.1.9"
            ) from exc
    migrate(conn)
    return conn


def init_db(path: str | Path) -> sqlite3.Connection:
    conn = connect(path)
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    conn.executescript(schema)
    now = now_ts()
    conn.execute(
        "INSERT OR IGNORE INTO banks(id, name, config, created_at) VALUES (?, ?, '{}', ?)",
        ("default", "default", now),
    )
    for key, value in config.DEFAULTS.items():
        conn.execute(
            "INSERT OR IGNORE INTO settings(key, value) VALUES (?, ?)",
            (key, json.dumps(value, ensure_ascii=False)),
        )
    migrate(conn)
    conn.commit()
    return conn


def ensure_bank(conn: sqlite3.Connection, bank_id: str) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO banks(id, name, config, created_at) VALUES (?, ?, '{}', ?)",
        (bank_id, bank_id, now_ts()),
    )


def audit(
    conn: sqlite3.Connection,
    action: str,
    actor: str | None = None,
    target_type: str | None = None,
    target_id: Any = None,
    detail: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        "INSERT INTO audit_log(ts, action, actor, target_type, target_id, detail) VALUES (?,?,?,?,?,?)",
        (
            now_ts(),
            action,
            actor,
            target_type,
            None if target_id is None else str(target_id),
            json.dumps(detail or {}, ensure_ascii=False, default=str),
        ),
    )


def db_path_from_arg(path: str | None) -> Path:
    if path:
        return Path(path).expanduser()
    env = __import__("os").environ.get("AESTHEZY_DB")
    if env:
        return Path(env).expanduser()
    return Path.cwd() / "aesthezy.db"
