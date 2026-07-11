"""Shared progress tracker for inference pipeline.

Used by app.py (async orchestrator) and pipeline.py (recall/feature stages)
to provide granular real-time progress logging.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

_task_progress: dict[int, dict[str, Any]] = {}

STEP_ORDER = ["recall", "feature", "predict", "report"]
STEP_LABELS = {
    "recall": "召回匹配",
    "feature": "特征提取",
    "predict": "模型推理",
    "report": "报告生成",
}


def add_log(task_id: int, msg: str) -> None:
    prog = _task_progress.get(task_id)
    if prog is None:
        return
    prog["logs"].append({
        "time": datetime.now().strftime("%H:%M:%S"),
        "msg": msg,
    })


def set_percent(task_id: int, percent: int) -> None:
    prog = _task_progress.get(task_id)
    if prog is None:
        return
    prog["percent"] = min(percent, 100)


def get_progress(task_id: int) -> dict[str, Any] | None:
    return _task_progress.get(task_id)
