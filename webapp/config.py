from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def get_data_dir() -> Path:
    return Path(os.environ.get("CTP_WEBAPP_DATA_DIR", PROJECT_ROOT / "web_runtime")).resolve()


def get_db_path() -> Path:
    return Path(os.environ.get("CTP_WEBAPP_DB_PATH", get_data_dir() / "app.db")).resolve()


def get_task_dir(task_id: int) -> Path:
    return get_data_dir() / "tasks" / str(task_id)


def get_upload_dir(task_id: int) -> Path:
    return get_task_dir(task_id) / "uploads"


def get_output_dir(task_id: int) -> Path:
    return get_task_dir(task_id) / "outputs"


def get_report_dir(task_id: int) -> Path:
    return get_output_dir(task_id) / "reports"


def get_domain_config_path() -> Path:
    return Path(__file__).parent / "domain_config.json"
