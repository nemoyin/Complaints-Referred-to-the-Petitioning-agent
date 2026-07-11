from __future__ import annotations

import json
import os
import pickle
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .config import PROJECT_ROOT, get_data_dir
from .database import create_task as db_create_task
from .database import get_task, init_db, list_tasks
from .datasets import save_dataset_upload
from .pipeline import FEATURE_COLUMNS, predict_risk, query_by_complaint, query_by_petition
from .pipeline import run_inference, run_recall, run_train
from .reports import generate_report
from .schemas import TaskCreate, WarningInput

# ── Progress tracking (shared with pipeline.py) ──
from .progress import _task_progress, add_log as _add_log

STEP_ORDER = ["recall", "feature", "predict", "report"]
STEP_LABELS = {
    "recall": "召回匹配",
    "feature": "特征提取",
    "predict": "模型推理",
    "report": "报告生成",
}


def _init_progress(task_id: int) -> None:
    _task_progress[task_id] = {
        "percent": 0,
        "stage": "recall",
        "stage_idx": 0,
        "message": "排队等待...",
        "logs": [],
        "steps": {s: {"status": "pending", "label": STEP_LABELS[s]} for s in STEP_ORDER},
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "finished_at": None,
    }


def _set_stage(task_id: int, stage: str) -> None:
    prog = _task_progress.get(task_id)
    if prog is None:
        return
    # Mark all prior steps as done
    idx = STEP_ORDER.index(stage) if stage in STEP_ORDER else 0
    for i, s in enumerate(STEP_ORDER):
        if i < idx:
            prog["steps"][s]["status"] = "done"
        elif s == stage:
            prog["steps"][s]["status"] = "active"
        else:
            prog["steps"][s]["status"] = "pending"
    prog["stage"] = stage
    prog["stage_idx"] = idx


def _set_error(task_id: int, msg: str) -> None:
    prog = _task_progress.get(task_id)
    if prog is None:
        return
    for s in STEP_ORDER:
        if prog["steps"][s]["status"] == "active":
            prog["steps"][s]["status"] = "error"
    prog["percent"] = -1
    prog["stage"] = "error"
    prog["message"] = msg
    _add_log(task_id, f"❌ {msg}")


def _set_done(task_id: int) -> None:
    prog = _task_progress.get(task_id)
    if prog is None:
        return
    for s in STEP_ORDER:
        prog["steps"][s]["status"] = "done"
    prog["percent"] = 100
    prog["stage"] = "done"
    prog["stage_idx"] = len(STEP_ORDER)
    prog["finished_at"] = datetime.now().isoformat(timespec="seconds")


def _run_inference_async(task_id: int) -> None:
    """Run full inference pipeline in background thread with detailed logs."""
    _init_progress(task_id)
    _add_log(task_id, "🚀 推理任务已启动")
    _add_log(task_id, f"任务ID: {task_id}")

    try:
        # ── Stage 1: Recall (skip if already done) ──
        _set_stage(task_id, "recall")
        from .config import get_output_dir
        candidate_path = get_output_dir(task_id) / "candidate_pairs.csv"
        if candidate_path.exists():
            pairs = pd.read_csv(candidate_path)
            n_pairs = len(pairs)
            _add_log(task_id, f"⏭️ 召回结果已存在，跳过召回阶段")
            _add_log(task_id, f"   候选对: {n_pairs} 对")
        else:
            _add_log(task_id, "开始召回阶段：实体提取 + 多路径匹配...")
            t0 = time.time()
            recall_result = run_recall(task_id)
            elapsed = time.time() - t0
            summary = recall_result.get("summary", {})
            n_pairs = summary.get("candidate_pairs", 0)
            n_complaints = summary.get("complaints", 0)
            n_petitions = summary.get("petitions", 0)
            _add_log(task_id, f"✅ 召回完成！耗时 {elapsed:.1f}s")
            _add_log(task_id, f"   投诉 {n_complaints} 条 × 信访 {n_petitions} 条 → 候选对 {n_pairs} 对")
            match_types = summary.get("match_types", {})
            if match_types:
                for mt, cnt in match_types.items():
                    _add_log(task_id, f"   - {mt}: {cnt} 对")

        # ── Stage 2: Feature ──
        _set_stage(task_id, "feature")
        _add_log(task_id, "开始特征提取：计算实体相似度、诉求相似度、事件相似度...")
        t0 = time.time()
        _task_progress[task_id]["percent"] = 20
        inference_result = run_inference(task_id)
        elapsed = time.time() - t0
        _add_log(task_id, f"✅ 特征提取 + 推理完成！耗时 {elapsed:.1f}s")
        infer_summary = inference_result.get("summary", {})
        _add_log(task_id, f"   总候选对: {infer_summary.get('total_candidates', 0)}")
        _add_log(task_id, f"   预测匹配: {infer_summary.get('predicted_matches', 0)}")
        _add_log(task_id, f"   高风险: {infer_summary.get('high_risk', 0)}, "
                 f"中风险: {infer_summary.get('mid_risk', 0)}, "
                 f"低风险: {infer_summary.get('low_risk', 0)}")

        # ── Stage 3: Predict ──
        _set_stage(task_id, "predict")
        _add_log(task_id, "模型预测完成，正在进行风险分级...")
        _task_progress[task_id]["percent"] = 85

        # ── Stage 4: Report ──
        _set_stage(task_id, "report")
        _add_log(task_id, "开始生成分析报告...")
        t0 = time.time()
        report = generate_report(task_id)
        elapsed = time.time() - t0
        _add_log(task_id, f"✅ 报告生成完成！耗时 {elapsed:.1f}s")
        artifacts = report.get("artifacts", {})
        _add_log(task_id, f"   Excel报告: {artifacts.get('excel', '')}")
        _add_log(task_id, f"   HTML报告: {artifacts.get('html', '')}")

        # Done
        _set_done(task_id)
        _add_log(task_id, "🎉 全部完成！可查看任务报告")

    except Exception as exc:
        _set_error(task_id, str(exc))
        _add_log(task_id, f"🔥 异常类型: {type(exc).__name__}")
        import traceback
        _add_log(task_id, traceback.format_exc()[:300])


def create_app() -> FastAPI:
    init_db()
    app = FastAPI(title="投诉转信访匹配分析平台", version="0.2.0")
    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    # ============================================================
    # Dashboard
    # ============================================================

    @app.get("/api/dashboard")
    def api_dashboard() -> dict[str, Any]:
        """System dashboard statistics."""
        from .database import connect as db_connect

        stats: dict[str, Any] = {
            "total_tasks": 0,
            "task_status_counts": {},
            "total_complaints": 0,
            "total_petitions": 0,
            "total_candidate_pairs": 0,
            "total_matches": 0,
            "recent_tasks": [],
        }

        with db_connect() as conn:
            # Task counts
            row = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()
            stats["total_tasks"] = row[0] if row else 0

            rows = conn.execute("SELECT status, COUNT(*) as cnt FROM tasks GROUP BY status").fetchall()
            stats["task_status_counts"] = {r["status"]: r["cnt"] for r in rows}

            # Recent tasks
            recent = conn.execute(
                "SELECT id, name, status, created_at FROM tasks ORDER BY id DESC LIMIT 5"
            ).fetchall()
            stats["recent_tasks"] = [dict(r) for r in recent]

            # Datasets counts
            c_row = conn.execute("SELECT SUM(row_count) FROM datasets WHERE source_type='complaint'").fetchone()
            stats["total_complaints"] = int(c_row[0] or 0)
            p_row = conn.execute("SELECT SUM(row_count) FROM datasets WHERE source_type='petition'").fetchone()
            stats["total_petitions"] = int(p_row[0] or 0)

        # Scan artifacts for inference results
        with db_connect() as conn:
            artifacts = conn.execute(
                "SELECT metadata_json FROM artifacts WHERE artifact_type='inference_results'"
            ).fetchall()
        for art in artifacts:
            meta = json.loads(art["metadata_json"])
            stats["total_candidate_pairs"] += meta.get("total_candidates", 0)
            stats["total_matches"] += meta.get("predicted_matches", 0)

        return stats

    # ============================================================
    # Tasks (with pagination)
    # ============================================================

    @app.get("/api/tasks")
    def api_list_tasks(
        page: int = Query(1, ge=1),
        page_size: int = Query(20, ge=1, le=100),
        status: str = Query("", description="filter by status"),
        q: str = Query("", description="search by name"),
    ) -> dict[str, Any]:
        from .database import connect as db_connect

        conditions = []
        params: list[Any] = []
        if status:
            conditions.append("status = ?")
            params.append(status)
        if q:
            conditions.append("name LIKE ?")
            params.append(f"%{q}%")

        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

        with db_connect() as conn:
            count_row = conn.execute(f"SELECT COUNT(*) FROM tasks {where}", params).fetchone()
            total = count_row[0] if count_row else 0

            offset = (page - 1) * page_size
            rows = conn.execute(
                f"SELECT id, name, description, status, created_at, updated_at FROM tasks {where} ORDER BY id DESC LIMIT ? OFFSET ?",
                [*params, page_size, offset],
            ).fetchall()

            items = [dict(r) for r in rows]

            # Attach dataset counts
            for item in items:
                ds = conn.execute(
                    "SELECT source_type, row_count FROM datasets WHERE task_id=?",
                    (item["id"],),
                ).fetchall()
                item["datasets_info"] = {d["source_type"]: d["row_count"] for d in ds}

        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": max(1, (total + page_size - 1) // page_size),
        }

    @app.delete("/api/tasks/{task_id}")
    def api_delete_task(task_id: int) -> dict:
        """Delete a task and its associated data."""
        from .database import connect as db_connect

        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")

        with db_connect() as conn:
            conn.execute("DELETE FROM datasets WHERE task_id = ?", (task_id,))
            conn.execute("DELETE FROM artifacts WHERE task_id = ?", (task_id,))
            conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))

        # Clean up files
        import shutil
        task_dir = get_output_dir(task_id).parent
        if task_dir.exists():
            shutil.rmtree(task_dir, ignore_errors=True)

        return {"status": "ok", "task_id": task_id}

    @app.get("/api/tasks/{task_id}")
    def api_get_task(task_id: int) -> dict:
        task = get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="task not found")
        return task

    @app.post("/api/tasks")
    def api_create_task(payload: TaskCreate) -> dict:
        return db_create_task(payload.name, payload.description)

    # ============================================================
    # Task operations (recall, train, inference, report)
    # ============================================================

    @app.post("/api/tasks/{task_id}/datasets/{source_type}")
    async def api_upload_dataset(task_id: int, source_type: str, file: UploadFile = File(...)) -> dict:
        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        try:
            return save_dataset_upload(task_id, source_type, file.filename or "upload.xlsx", file.file)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tasks/{task_id}/recall")
    def api_recall(task_id: int) -> dict:
        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        try:
            return run_recall(task_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tasks/{task_id}/train")
    def api_train(task_id: int) -> dict:
        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        try:
            return run_train(task_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tasks/{task_id}/inference")
    def api_inference(task_id: int) -> dict:
        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        try:
            return run_inference(task_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tasks/{task_id}/inference/async")
    def api_inference_async(task_id: int) -> dict:
        """Start async inference with progress tracking."""
        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")

        if task_id in _task_progress and _task_progress[task_id].get("stage") not in ("error", "done"):
            raise HTTPException(status_code=400, detail="推理任务正在进行中")

        _task_progress[task_id] = {"percent": 0, "stage": "queued", "message": "排队等待..."}
        thread = threading.Thread(target=_run_inference_async, args=(task_id,), daemon=True)
        thread.start()
        return {"status": "ok", "task_id": task_id, "message": "推理已启动"}

    @app.get("/api/tasks/{task_id}/progress")
    def api_task_progress(task_id: int) -> dict[str, Any]:
        """Get async task progress with detailed logs and step status."""
        progress = _task_progress.get(task_id)
        if progress is None:
            # Check if task already has results (synchronous completion)
            task = get_task(task_id)
            if task and task.get("status") in ("inferred", "reported"):
                return {
                    "task_id": task_id,
                    "percent": 100,
                    "stage": "done",
                    "stage_idx": 4,
                    "message": "已完成",
                    "logs": [{"time": "--", "msg": "推理已完成，可查看报告"}],
                    "steps": {s: {"status": "done", "label": STEP_LABELS[s]} for s in STEP_ORDER},
                    "started_at": task.get("created_at"),
                    "finished_at": task.get("updated_at"),
                }
            return {
                "task_id": task_id,
                "percent": 0,
                "stage": "unknown",
                "stage_idx": -1,
                "message": "无进度信息",
                "logs": [],
                "steps": {s: {"status": "pending", "label": STEP_LABELS[s]} for s in STEP_ORDER},
            }

        # Return limited fields for polling efficiency
        return {
            "task_id": task_id,
            "percent": progress.get("percent", 0),
            "stage": progress.get("stage", "unknown"),
            "stage_idx": progress.get("stage_idx", -1),
            "message": progress.get("message", ""),
            "logs": progress.get("logs", []),
            "steps": progress.get("steps", {}),
            "started_at": progress.get("started_at"),
            "finished_at": progress.get("finished_at"),
        }

    @app.post("/api/tasks/{task_id}/report")
    def api_report(task_id: int) -> dict:
        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        try:
            artifacts = generate_report(task_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "ok", "task_id": task_id, "artifacts": artifacts}

    @app.get("/api/tasks/{task_id}/report/data")
    def api_report_data(task_id: int) -> dict[str, Any]:
        """Return structured report data for frontend visualization."""
        from .reports import get_report_data

        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        try:
            return get_report_data(task_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ============================================================
    # Model Management
    # ============================================================

    @app.get("/api/models")
    def api_list_models() -> list[dict[str, Any]]:
        """List all available models (pretrained + trained per-task)."""
        models_dir = PROJECT_ROOT / "models"
        models_list: list[dict[str, Any]] = []

        if models_dir.exists():
            for pkl_file in sorted(models_dir.glob("*.pkl")):
                name = pkl_file.stem
                config_path = models_dir / f"feature_config.json"
                # Look for config with matching prefix
                alt_configs = list(models_dir.glob(f"{name}.json")) + list(models_dir.glob(f"feature_config*.json"))
                config: dict[str, Any] = {"feature_cols": FEATURE_COLUMNS, "threshold": 0.5}
                for cfg_path in alt_configs[:1]:
                    try:
                        config = json.loads(cfg_path.read_text(encoding="utf-8"))
                    except Exception:
                        pass

                # Try to get feature importance
                try:
                    with pkl_file.open("rb") as f:
                        m = pickle.load(f)
                    importance = None
                    if hasattr(m, "feature_importances_"):
                        importance = {
                            FEATURE_COLUMNS[i]: float(v)
                            for i, v in enumerate(m.feature_importances_)
                        }
                    elif hasattr(m, "coef_"):
                        importance = {
                            FEATURE_COLUMNS[i]: float(v)
                            for i, v in enumerate(m.coef_[0])
                        }
                except Exception:
                    importance = None

                models_list.append({
                    "name": name,
                    "path": str(pkl_file),
                    "size_kb": round(pkl_file.stat().st_size / 1024, 1),
                    "feature_columns": FEATURE_COLUMNS,
                    "feature_importance": importance,
                    "threshold": config.get("threshold", config.get("threshold", 0.5)),
                    "algorithm": config.get("algorithm", "xgboost"),
                    "is_pretrained": True,
                })

        return models_list

    @app.get("/api/models/{model_name}")
    def api_model_detail(model_name: str) -> dict[str, Any]:
        """Get detailed info about a specific model."""
        models_dir = PROJECT_ROOT / "models"
        pkl_path = models_dir / f"{model_name}.pkl"
        if not pkl_path.exists():
            raise HTTPException(status_code=404, detail="模型不存在")

        config: dict[str, Any] = {}
        for cfg_path in models_dir.glob("*.json"):
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if cfg.get("feature_cols") == FEATURE_COLUMNS:
                    config = cfg
            except Exception:
                pass

        return {
            "name": model_name,
            "path": str(pkl_path),
            "config": config,
            "feature_columns": FEATURE_COLUMNS,
        }

    # Note: model training is handled via task train API

    # ============================================================
    # Query APIs
    # ============================================================

    @app.get("/api/tasks/{task_id}/query/complaint/{complaint_id}")
    def api_query_by_complaint(task_id: int, complaint_id: str) -> list[dict]:
        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        try:
            return query_by_complaint(task_id, complaint_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/tasks/{task_id}/query/petition/{petition_id}")
    def api_query_by_petition(task_id: int, petition_id: str) -> list[dict]:
        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        try:
            return query_by_petition(task_id, petition_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tasks/{task_id}/warn")
    def api_warning_model(task_id: int, payload: WarningInput) -> dict:
        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        try:
            return predict_risk(
                task_id,
                entity_similarity=payload.entity_similarity,
                demand_similarity=payload.demand_similarity,
                event_similarity=payload.event_similarity,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ============================================================
    # Sample template download
    # ============================================================

    @app.get("/api/samples/labels-template")
    def api_labels_template() -> dict[str, Any]:
        """Return sample labels template structure."""
        return {
            "columns": ["complaint_id", "petition_id", "label"],
            "description": "complaint_id: 投诉工单编号, petition_id: 信访件编号, label: 1(匹配)/0(不匹配)",
            "sample_rows": [
                {"complaint_id": "C001", "petition_id": "P001", "label": 1},
                {"complaint_id": "C002", "petition_id": "P002", "label": 0},
            ],
        }

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (static_dir / "index.html").read_text(encoding="utf-8")

    return app


app = create_app()
