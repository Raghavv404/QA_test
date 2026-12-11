"""Persist inspection records and operator decisions in SQLite."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class ReviewStore:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "inspections.sqlite3"
        with self.connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS inspections (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    result TEXT NOT NULL,
                    queued INTEGER NOT NULL,
                    decision TEXT,
                    reviewed_at TEXT
                )
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database)
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, result: dict):
        with self.connect() as db:
            db.execute(
                "INSERT INTO inspections (id, created_at, result, queued) VALUES (?, ?, ?, ?)",
                (result["id"], timestamp(), json.dumps(result, allow_nan=False),
                 result["decision"] == "review"),
            )

    def list(self, reviewed: bool = False):
        condition = "decision IS NOT NULL" if reviewed else "decision IS NULL"
        with self.connect() as db:
            rows = db.execute(f"""
                SELECT result, decision, reviewed_at FROM inspections
                WHERE queued = 1 AND {condition}
                ORDER BY created_at {'DESC' if reviewed else 'ASC'}
            """).fetchall()
        return [dict(json.loads(result), operator_decision=decision, reviewed_at=reviewed_at)
                for result, decision, reviewed_at in rows]

    def decide(self, inspection_id: str, decision: str) -> bool:
        if decision not in {"pass", "fail"}:
            raise ValueError("Operator decision must be pass or fail")
        with self.connect() as db:
            result = db.execute("""
                UPDATE inspections SET decision = ?, reviewed_at = ?
                WHERE id = ? AND queued = 1 AND decision IS NULL
            """, (decision, timestamp(), inspection_id))
            return result.rowcount == 1
