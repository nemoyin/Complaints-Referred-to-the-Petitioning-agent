"""Shared progress tracker for inference pipeline and report generation.

Used by app.py (async orchestrator), pipeline.py (recall/feature stages),
and reports.py (9-table report generation) to provide granular real-time
progress logging.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

_task_progress: dict[int, dict[str, Any]] = {}
_report_progress: dict[int, dict[str, Any]] = {}

STEP_ORDER = ["recall", "feature", "predict", "report"]
STEP_LABELS = {
    "recall": "召回匹配",
    "feature": "特征提取",
    "predict": "模型推理",
    "report": "报告生成",
}

REPORT_TABLE_LABELS = {
    "table_1": "生成报告 1/9: 按类型统计转化率",
    "table_2": "生成报告 2/9: 初次投诉→信访时间",
    "table_3": "生成报告 3/9: 投诉次数分布",
    "table_4": "生成报告 4/9: 年龄分布",
    "table_5": "生成报告 5/9: 高频词",
    "table_6": "生成报告 6/9: 初次登记层级",
    "table_7": "生成报告 7/9: 初访化解率",
    "table_8": "生成报告 8/9: 初访转重复访",
    "table_9": "生成报告 9/9: 重复访层级变化",
}

REPORT_STEP_ORDER = [f"table_{i}" for i in range(1, 10)]


# ── Inference progress ──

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


# ── Report generation progress ──

def init_report_progress(task_id: int, threshold: float, pair_count: int) -> None:
    """Initialize report generation progress tracking."""
    _report_progress[task_id] = {
        "percent": 0,
        "stage": "table_1",
        "table_idx": 0,
        "message": "开始生成报告...",
        "logs": [],
        "threshold": threshold,
        "pair_count": pair_count,
        "steps": {s: {"status": "pending", "label": REPORT_TABLE_LABELS[s]} for s in REPORT_STEP_ORDER},
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "finished_at": None,
    }


def set_report_step(task_id: int, table_id: int) -> None:
    """Advance report progress to a specific table step."""
    prog = _report_progress.get(task_id)
    if prog is None:
        return
    step_key = f"table_{table_id}"
    idx = table_id - 1
    for i, s in enumerate(REPORT_STEP_ORDER):
        if i < idx:
            prog["steps"][s]["status"] = "done"
        elif s == step_key:
            prog["steps"][s]["status"] = "active"
        else:
            prog["steps"][s]["status"] = "pending"
    prog["stage"] = step_key
    prog["table_idx"] = idx
    prog["percent"] = int(table_id / 9 * 100)
    prog["message"] = REPORT_TABLE_LABELS.get(step_key, step_key)


def add_report_log(task_id: int, msg: str) -> None:
    """Add a log entry to the report progress tracker."""
    prog = _report_progress.get(task_id)
    if prog is None:
        return
    prog["logs"].append({
        "time": datetime.now().strftime("%H:%M:%S"),
        "msg": msg,
    })


def set_report_done(task_id: int) -> None:
    """Mark report generation as done."""
    prog = _report_progress.get(task_id)
    if prog is None:
        return
    for s in REPORT_STEP_ORDER:
        prog["steps"][s]["status"] = "done"
    prog["percent"] = 100
    prog["stage"] = "done"
    prog["table_idx"] = 9
    prog["finished_at"] = datetime.now().isoformat(timespec="seconds")


def set_report_error(task_id: int, msg: str) -> None:
    """Mark report generation as errored."""
    prog = _report_progress.get(task_id)
    if prog is None:
        return
    for s in REPORT_STEP_ORDER:
        if prog["steps"][s]["status"] == "active":
            prog["steps"][s]["status"] = "error"
    prog["percent"] = -1
    prog["stage"] = "error"
    prog["message"] = msg
    add_report_log(task_id, f"❌ {msg}")


def get_report_progress(task_id: int) -> dict[str, Any] | None:
    """Get report generation progress."""
    return _report_progress.get(task_id)
