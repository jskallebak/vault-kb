"""SQLite-backed sync state store for vault-kb."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from typing import Optional

from src.utils.logging import get_logger

logger = get_logger(__name__)

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS file_sync_state (
    file_path       TEXT PRIMARY KEY,
    mtime           REAL    NOT NULL,
    size            INTEGER NOT NULL,
    content_hash    TEXT    NOT NULL,
    last_indexed_at TEXT    NOT NULL,
    status          TEXT    NOT NULL
);
"""


class StateStore:
    """Manages per-file sync state in a local SQLite database.

    Parameters
    ----------
    db_path:
        Path to the SQLite file.  Parent directories are created automatically.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(_CREATE_TABLE)
        self._conn.commit()
        logger.debug("StateStore opened", extra={"db_path": db_path})

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, path: str) -> Optional[dict]:
        """Return the sync record for *path*, or ``None`` if not found."""
        cur = self._conn.execute(
            "SELECT * FROM file_sync_state WHERE file_path = ?", (path,)
        )
        row = cur.fetchone()
        return dict(row) if row else None

    def upsert(
        self,
        path: str,
        mtime: float,
        size: int,
        content_hash: str,
        status: str,
    ) -> None:
        """Insert or update the sync record for *path*."""
        now = datetime.now(tz=timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT INTO file_sync_state
                (file_path, mtime, size, content_hash, last_indexed_at, status)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_path) DO UPDATE SET
                mtime           = excluded.mtime,
                size            = excluded.size,
                content_hash    = excluded.content_hash,
                last_indexed_at = excluded.last_indexed_at,
                status          = excluded.status
            """,
            (path, mtime, size, content_hash, now, status),
        )
        self._conn.commit()

    def mark_deleted(self, path: str) -> None:
        """Mark a file as deleted (update status; keep the record for audit)."""
        now = datetime.now(tz=timezone.utc).isoformat()
        self._conn.execute(
            """
            UPDATE file_sync_state
               SET status = 'deleted', last_indexed_at = ?
             WHERE file_path = ?
            """,
            (now, path),
        )
        self._conn.commit()

    def get_all_indexed(self) -> list[dict]:
        """Return all records that are currently in an *indexed* state."""
        cur = self._conn.execute(
            "SELECT * FROM file_sync_state WHERE status = 'indexed'"
        )
        return [dict(row) for row in cur.fetchall()]

    def close(self) -> None:
        """Close the underlying database connection."""
        self._conn.close()
        logger.debug("StateStore closed", extra={"db_path": self._db_path})

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "StateStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
