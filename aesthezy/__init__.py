"""Aesthezy — local-first, single-file agent memory."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from . import config, db
from .forget import forget as _forget
from .recall import pin as _pin
from .recall import recall as _recall
from .retain import RetainError, ingest_file as _ingest_file
from .retain import retain as _retain
from .trust import review_approve as _review_approve
from .trust import review_list as _review_list
from .trust import review_reject as _review_reject
from .undo import undo_last as _undo_last

__version__ = "0.1.0"
__all__ = ["Memory", "RetainError", "__version__"]


class Memory:
    """Single-file memory: retain -> recall -> trust -> forget."""

    def __init__(self, path: str | Path = "aesthezy.db", bank: str = "default", offline: bool | None = None) -> None:
        self.path = Path(path)
        self.bank = bank
        self.offline = offline
        if not self.path.exists():
            self.conn = db.init_db(self.path)
        else:
            self.conn = db.connect(self.path)
            if config.get_setting(self.conn, "schema_version", None) is None:
                self.conn.close()
                self.conn = db.init_db(self.path)
        db.ensure_bank(self.conn, bank)
        self.conn.commit()

    def retain(self, payload: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("bank_id", self.bank)
        kwargs.setdefault("offline", self.offline)
        return _retain(self.conn, payload, **kwargs)

    def ingest(self, path: str | Path, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("bank_id", self.bank)
        kwargs.setdefault("offline", self.offline)
        return _ingest_file(self.conn, path, **kwargs)

    def recall(self, query: str, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("bank_id", self.bank)
        kwargs.setdefault("offline", self.offline)
        return _recall(self.conn, query, **kwargs)

    def forget(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("bank_id", self.bank)
        return _forget(self.conn, self.path, **kwargs)

    def undo(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("bank_id", self.bank)
        return _undo_last(self.conn, **kwargs)

    def pin(self, fact_id: int, pinned: bool = True) -> dict[str, Any]:
        return _pin(self.conn, fact_id, pinned=pinned)

    def unpin(self, fact_id: int) -> dict[str, Any]:
        return _pin(self.conn, fact_id, pinned=False)

    def review_list(self) -> list[dict[str, Any]]:
        return _review_list(self.conn, self.bank)

    def review_approve(self, target_type: str, target_id: int) -> dict[str, Any]:
        with self.conn:
            return _review_approve(self.conn, target_type, target_id)

    def review_reject(self, target_type: str, target_id: int) -> dict[str, Any]:
        with self.conn:
            return _review_reject(self.conn, target_type, target_id)

    def audit(self, limit: int = 50, action: str | None = None) -> list[dict[str, Any]]:
        if action:
            rows = self.conn.execute(
                "SELECT * FROM audit_log WHERE action=? ORDER BY id DESC LIMIT ?", (action, limit)
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Memory":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
