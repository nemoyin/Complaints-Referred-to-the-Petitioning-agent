from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from .config import get_db_path


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'created',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id INTEGER NOT NULL,
                source_type TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                sheet_names TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                column_count INTEGER NOT NULL,
                columns_json TEXT NOT NULL,
                validation_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(task_id, source_type),
                FOREIGN KEY(task_id) REFERENCES tasks(id)
            );

            CREATE TABLE IF NOT EXISTS artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id INTEGER NOT NULL,
                artifact_type TEXT NOT NULL,
                path TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY(task_id) REFERENCES tasks(id)
            );

            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id INTEGER NOT NULL,
                report_type TEXT NOT NULL DEFAULT 'enhanced_9table',
                filter_threshold REAL NOT NULL DEFAULT 0.5,
                pair_count INTEGER NOT NULL DEFAULT 0,
                pdf_path TEXT,
                html_path TEXT,
                excel_path TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY(task_id) REFERENCES tasks(id)
            );
            """
        )


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def create_task(name: str, description: str = "") -> dict[str, Any]:
    timestamp = now_iso()
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO tasks(name, description, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (name, description, "created", timestamp, timestamp),
        )
        task_id = int(cur.lastrowid)
        return get_task(task_id) or {"id": task_id, "name": name, "description": description, "status": "created"}


def get_task(task_id: int) -> dict[str, Any] | None:
    with connect() as conn:
        task = row_to_dict(conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone())
        if task is None:
            return None
        datasets = [dict(row) for row in conn.execute("SELECT * FROM datasets WHERE task_id = ? ORDER BY source_type", (task_id,))]
        for dataset in datasets:
            dataset["sheet_names"] = json.loads(dataset["sheet_names"])
            dataset["columns"] = json.loads(dataset.pop("columns_json"))
            dataset["validation"] = json.loads(dataset.pop("validation_json"))
        artifacts = [dict(row) for row in conn.execute("SELECT * FROM artifacts WHERE task_id = ? ORDER BY created_at", (task_id,))]
        for artifact in artifacts:
            artifact["metadata"] = json.loads(artifact.pop("metadata_json"))
        task["datasets"] = datasets
        task["artifacts"] = artifacts
        return task


def list_tasks() -> list[dict[str, Any]]:
    with connect() as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM tasks ORDER BY id DESC")]


def update_task_status(task_id: int, status: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE tasks SET status = ?, updated_at = ? WHERE id = ?", (status, now_iso(), task_id))


def upsert_dataset(
    task_id: int,
    source_type: str,
    original_filename: str,
    stored_path: Path,
    sheet_names: list[str],
    row_count: int,
    column_count: int,
    columns: list[str],
    validation: dict[str, Any],
) -> dict[str, Any]:
    timestamp = now_iso()
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO datasets(task_id, source_type, original_filename, stored_path, sheet_names, row_count,
                                 column_count, columns_json, validation_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_id, source_type) DO UPDATE SET
                original_filename=excluded.original_filename,
                stored_path=excluded.stored_path,
                sheet_names=excluded.sheet_names,
                row_count=excluded.row_count,
                column_count=excluded.column_count,
                columns_json=excluded.columns_json,
                validation_json=excluded.validation_json,
                created_at=excluded.created_at
            """,
            (
                task_id,
                source_type,
                original_filename,
                str(stored_path),
                json.dumps(sheet_names, ensure_ascii=False),
                row_count,
                column_count,
                json.dumps(columns, ensure_ascii=False),
                json.dumps(validation, ensure_ascii=False),
                timestamp,
            ),
        )
        conn.execute("UPDATE tasks SET status = ?, updated_at = ? WHERE id = ?", ("data_uploaded", timestamp, task_id))
        row = conn.execute("SELECT * FROM datasets WHERE task_id = ? AND source_type = ?", (task_id, source_type)).fetchone()
        dataset = dict(row)
    dataset["sheet_names"] = json.loads(dataset["sheet_names"])
    dataset["columns"] = json.loads(dataset.pop("columns_json"))
    dataset["validation"] = json.loads(dataset.pop("validation_json"))
    return dataset


def add_artifact(task_id: int, artifact_type: str, path: Path, metadata: dict[str, Any] | None = None) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO artifacts(task_id, artifact_type, path, metadata_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (task_id, artifact_type, str(path), json.dumps(metadata or {}, ensure_ascii=False), now_iso()),
        )


def add_report_record(
    task_id: int,
    report_type: str = "enhanced_9table",
    filter_threshold: float = 0.5,
    pair_count: int = 0,
    pdf_path: str = "",
    html_path: str = "",
    excel_path: str = "",
    metadata: dict[str, Any] | None = None,
) -> int:
    """Insert a report generation record and return its ID."""
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO reports(task_id, report_type, filter_threshold, pair_count,
               pdf_path, html_path, excel_path, metadata_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                task_id, report_type, filter_threshold, pair_count,
                pdf_path, html_path, excel_path,
                json.dumps(metadata or {}, ensure_ascii=False), now_iso(),
            ),
        )
        return int(cur.lastrowid)


def get_report_record(task_id: int) -> dict[str, Any] | None:
    """Get the most recent report record for a task."""
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM reports WHERE task_id = ? ORDER BY id DESC LIMIT 1",
            (task_id,),
        ).fetchone()
        if row is None:
            return None
        record = dict(row)
        record["metadata"] = json.loads(record.pop("metadata_json"))
        return record


def list_report_records(task_id: int) -> list[dict[str, Any]]:
    """List all report records for a task."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM reports WHERE task_id = ? ORDER BY id DESC",
            (task_id,),
        ).fetchall()
        records = []
        for row in rows:
            record = dict(row)
            record["metadata"] = json.loads(record.pop("metadata_json"))
            records.append(record)
        return records
