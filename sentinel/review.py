"""A tiny SQLite review store for the human-in-the-loop workflow."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import pandas as pd

from .config import REVIEW_STATUSES


class ReviewStore:
    """Persist reviewer decisions and notes across dashboard sessions.

    Keyed by (dataset_id, source_row). The dataset id is a short fingerprint of
    the results file, so the project data and uploaded files do not mix.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=30)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS reviews (
                    dataset_id TEXT NOT NULL,
                    source_row INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    note TEXT DEFAULT '',
                    reviewer TEXT DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (dataset_id, source_row)
                )
                """
            )
            con.commit()

    def upsert(self, dataset_id: str, source_row: int, status: str, note: str = "", reviewer: str = "") -> None:
        if status not in REVIEW_STATUSES:
            raise ValueError(f"Unknown review status: {status}")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO reviews (dataset_id, source_row, status, note, reviewer, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id, source_row) DO UPDATE SET
                    status=excluded.status,
                    note=excluded.note,
                    reviewer=excluded.reviewer,
                    updated_at=excluded.updated_at
                """,
                (dataset_id, int(source_row), status, note, reviewer, now),
            )
            con.commit()

    def all(self, dataset_id: str) -> pd.DataFrame:
        with self._connect() as con:
            df = pd.read_sql_query(
                "SELECT source_row, status, note, reviewer, updated_at FROM reviews WHERE dataset_id = ?",
                con,
                params=(dataset_id,),
            )
        return df

    def counts(self, dataset_id: str) -> Dict[str, int]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT status, COUNT(*) AS n FROM reviews WHERE dataset_id = ? GROUP BY status",
                (dataset_id,),
            ).fetchall()
        return {r["status"]: int(r["n"]) for r in rows}

    def delete(self, dataset_id: str, source_row: int) -> None:
        with self._connect() as con:
            con.execute(
                "DELETE FROM reviews WHERE dataset_id = ? AND source_row = ?",
                (dataset_id, int(source_row)),
            )
            con.commit()
