import sqlite3
from pathlib import Path
from typing import Optional

from src.config import CACHE_DB_PATH


DDL = """
CREATE TABLE IF NOT EXISTS rag_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    answer TEXT NOT NULL,
    retrieval_mode TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


class RagCache:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or CACHE_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(DDL)
            conn.commit()
        finally:
            conn.close()

    def get(self, query: str) -> Optional[str]:
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.execute(
                "SELECT answer FROM rag_cache WHERE query = ? ORDER BY created_at DESC LIMIT 1",
                (query,),
            )
            row = cur.fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    def set(self, query: str, answer: str, retrieval_mode: str) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                "INSERT INTO rag_cache (query, answer, retrieval_mode) VALUES (?, ?, ?)",
                (query, answer, retrieval_mode),
            )
            conn.commit()
        finally:
            conn.close()
