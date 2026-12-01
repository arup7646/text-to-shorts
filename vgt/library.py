"""A tiny sqlite project library, mirroring the app's local Room database."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    slug        TEXT PRIMARY KEY,
    name        TEXT,
    status      TEXT,
    style       TEXT,
    scenes      INTEGER DEFAULT 0,
    out_path    TEXT,
    created_at  REAL,
    updated_at  REAL,
    meta        TEXT
);
"""


class Library:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def upsert(self, project, meta: Optional[Dict[str, Any]] = None) -> None:
        now = time.time()
        style = project.style.name if hasattr(project.style, "name") else str(project.style)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT created_at FROM projects WHERE slug = ?", (project.slug,)
            ).fetchone()
            created = row["created_at"] if row else now
            conn.execute(
                """
                INSERT INTO projects (slug, name, status, style, scenes, out_path, created_at, updated_at, meta)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(slug) DO UPDATE SET
                    name=excluded.name,
                    status=excluded.status,
                    style=excluded.style,
                    scenes=excluded.scenes,
                    out_path=excluded.out_path,
                    updated_at=excluded.updated_at,
                    meta=excluded.meta
                """,
                (
                    project.slug,
                    project.name,
                    project.status,
                    style,
                    len(project.scenes),
                    project.out_path,
                    created,
                    now,
                    json.dumps(meta or project.meta or {}),
                ),
            )

    def list(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM projects ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            try:
                item["meta"] = json.loads(item.get("meta") or "{}")
            except json.JSONDecodeError:
                item["meta"] = {}
            result.append(item)
        return result

    def get(self, slug: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM projects WHERE slug = ?", (slug,)).fetchone()
        return dict(row) if row else None

    def delete(self, slug: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM projects WHERE slug = ?", (slug,))
        return cur.rowcount > 0
