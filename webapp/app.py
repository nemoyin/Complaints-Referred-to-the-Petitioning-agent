from __future__ import annotations

import json
import os
import pickle
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# Thread safety lock for async task/report start
_async_lock = threading.Lock()

import numpy as np
import pandas as pd

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .config import PROJECT_ROOT, get_data_dir, get_output_dir, get_report_dir
from .database import create_task as db_create_task
from .database import get_task, init_db, list_tasks, get_report_record
from .datasets import save_dataset_upload
from .pipeline import FEATURE_COLUMNS, predict_risk, query_by_complaint, query_by_petition
from .pipeline import run_inference, run_recall, run_train
from .reports import generate_report, get_enhanced_report_data, generate_enhanced_report
from .schemas import TaskCreate, WarningInput, ReportGenerateRequest, InferenceRequest, SinglePredictRequest, BatchPredictRequest

# ── Progress tracking (shared with pipeline.py) ──
from .progress import _task_progress, add_log as _add_log

STEP_ORDER = ["recall", "feature", "predict", "report"]
STEP_LABELS = {
    "recall": "召回匹配",
    "feature": "特征提取",
    "predict": "模型推理",
    "report": "报告生成",
}

REPORT_STEP_ORDER = [f"table_{i}" for i in range(1, 10)]
REPORT_STEP_LABELS = {
    "table_1": "生成报告 1/9: 转化率表",
    "table_2": "生成报告 2/9: 转化时间",
    "table_3": "生成报告 3/9: 投诉次数",
    "table_4": "生成报告 4/9: 年龄分布",
    "table_5": "生成报告 5/9: 高频词",
    "table_6": "生成报告 6/9: 登记层级",
    "table_7": "生成报告 7/9: 化解率",
    "table_8": "生成报告 8/9: 重复访",
    "table_9": "生成报告 9/9: 层级变化",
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


def _run_inference_async(task_id: int, model_name: str = "") -> None:
    """Run full inference pipeline in background thread with detailed logs."""
    _init_progress(task_id)
    _add_log(task_id, "🚀 推理任务已启动")
    _add_log(task_id, f"任务ID: {task_id}")
    if model_name:
        _add_log(task_id, f"🔧 使用模型: {model_name}")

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
        inference_result = run_inference(task_id, model_name=model_name)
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


def _run_report_async(task_id: int, threshold: float, pair_ids: list[str] | None) -> None:
    """Run enhanced report generation in background thread with progress tracking."""
    from .progress import _report_progress, add_report_log as _rlog

    try:
        _rlog(task_id, "🚀 开始生成增强分析报告")
        _rlog(task_id, f"筛选阈值: event_similarity >= {threshold}")

        result = generate_enhanced_report(
            task_id, threshold=threshold, pair_ids=pair_ids, progress_callback=True,
        )
        _rlog(task_id, f"✅ 报告生成完成，共 {result.get('pair_count', 0)} 对")
    except Exception as exc:
        from .progress import set_report_error
        set_report_error(task_id, str(exc))
        _rlog(task_id, f"🔥 报告生成失败: {exc}")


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
    def api_inference(task_id: int, body: InferenceRequest | None = None) -> dict:
        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        model_name = body.model_name if body else ""
        try:
            return run_inference(task_id, model_name=model_name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tasks/{task_id}/inference/async")
    def api_inference_async(task_id: int, body: InferenceRequest | None = None) -> dict:
        """Start async inference with progress tracking."""
        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        model_name = body.model_name if body else ""

        with _async_lock:
            if task_id in _task_progress and _task_progress[task_id].get("stage") not in ("error", "done"):
                raise HTTPException(status_code=400, detail="推理任务正在进行中")
            _task_progress[task_id] = {"percent": 0, "stage": "queued", "message": "排队等待..."}
            thread = threading.Thread(target=_run_inference_async, args=(task_id, model_name), daemon=True)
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

    # ============================================================
    # Labeling Tool APIs
    # ============================================================

    @app.get("/api/tasks/{task_id}/pairs/labeling")
    def api_pairs_for_labeling(
        task_id: int,
        limit: int = Query(500, ge=1, le=5000, description="Max pairs to return"),
        offset: int = Query(0, ge=0, description="Starting offset"),
    ) -> dict[str, Any]:
        """Return enriched candidate pairs for the labeling tool.

        Merges candidate_pairs.csv with full complaint/petition metadata.
        Supports pagination via limit/offset.
        """
        from .pipeline import load_or_create_pairs, read_source

        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")

        try:
            pairs = load_or_create_pairs(task_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        total_pairs = int(len(pairs))

        # Slice for pagination
        pairs = pairs.iloc[offset:offset + limit]

        # Load source data for metadata enrichment
        complaints = read_source(task_id, "complaint")
        petitions = read_source(task_id, "petition")

        # Build complaint metadata map
        comp_id_col = "工单编号"
        comp_cols = [comp_id_col]
        for col in ["来电时间", "投诉内容", "来电内容", "办理单位",
                     "态度满意度", "结果满意度", "投诉类型", "来电类别"]:
            if col in complaints.columns:
                comp_cols.append(col)
        comp_meta = complaints[comp_cols].copy()
        comp_meta["complaint_id"] = comp_meta[comp_id_col].astype(str)

        # Build petition metadata map
        pet_id_col = "信访件编号"
        pet_cols = [pet_id_col]
        for col in ["标题", "内容分类", "概况信息", "投诉内容", "信访目的",
                     "所属系统", "信访人姓名", "信访日期", "登记单位"]:
            if col in petitions.columns:
                pet_cols.append(col)
        pet_meta = petitions[pet_cols].copy()
        pet_meta["petition_id"] = pet_meta[pet_id_col].astype(str)

        # Merge
        enriched = pairs.merge(
            comp_meta.drop(columns=[comp_id_col], errors="ignore"),
            on="complaint_id", how="left", suffixes=("", "_comp")
        ).merge(
            pet_meta.drop(columns=[pet_id_col], errors="ignore"),
            on="petition_id", how="left", suffixes=("", "_pet")
        )

        # Rename key columns to labeling-tool-friendly names
        rename = {}
        if "来电时间" in enriched.columns:
            rename["来电时间"] = "complaint_time"
        if "投诉内容" in enriched.columns:
            rename["投诉内容"] = "complaint_text"
        elif "来电内容" in enriched.columns:
            rename["来电内容"] = "complaint_text"
        if "办理单位" in enriched.columns:
            rename["办理单位"] = "complaint_dept"
        if "态度满意度" in enriched.columns:
            rename["态度满意度"] = "complaint_satisfaction_attitude"
        if "结果满意度" in enriched.columns:
            rename["结果满意度"] = "complaint_satisfaction_result"
        if "标题" in enriched.columns:
            rename["标题"] = "petition_title"
        if "内容分类" in enriched.columns:
            rename["内容分类"] = "petition_category"
        if "概况信息" in enriched.columns:
            rename["概况信息"] = "petition_summary"
        if "信访人姓名" in enriched.columns:
            rename["信访人姓名"] = "petition_name"
        if "信访日期" in enriched.columns:
            rename["信访日期"] = "petition_time"
        if "信访目的" in enriched.columns:
            rename["信访目的"] = "petition_purpose"
        if "所属系统" in enriched.columns:
            rename["所属系统"] = "petition_system"
        enriched.rename(columns=rename, inplace=True)

        # Fill missing
        for col in ["complaint_time", "complaint_dept", "complaint_satisfaction_attitude",
                     "complaint_satisfaction_result", "petition_title", "petition_category",
                     "petition_summary", "petition_name", "petition_time",
                     "petition_purpose", "petition_system"]:
            if col not in enriched.columns:
                enriched[col] = ""

        enriched = enriched.fillna("")

        # Add label/remark columns if not present
        if "label" not in enriched.columns:
            enriched["label"] = ""
        if "remark" not in enriched.columns:
            enriched["remark"] = ""

        # Convert to records
        records = []
        for _, row in enriched.iterrows():
            rec = {}
            for col in enriched.columns:
                val = row[col]
                if isinstance(val, (np.floating, float)):
                    if pd.isna(val):
                        rec[col] = None
                    else:
                        rec[col] = round(float(val), 6)
                elif isinstance(val, (np.integer,)):
                    rec[col] = int(val) if not pd.isna(val) else None
                else:
                    rec[col] = str(val)
            records.append(rec)

        return {
            "task_id": task_id,
            "total": total_pairs,
            "returned": len(records),
            "limit": limit,
            "offset": offset,
            "columns": list(enriched.columns),
            "pairs": records,
        }

    @app.post("/api/tasks/{task_id}/labels")
    def api_save_labels(task_id: int, body: dict[str, Any]) -> dict:
        """Save labeled pairs as a labels dataset for the task.

        Expects: {"labels": [{"pair_id": "...", "label": "1"|"0"|"skip", "remark": "..."}, ...]}
        """
        import pandas as pd

        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")

        label_records = body.get("labels", [])
        if not label_records:
            raise HTTPException(status_code=400, detail="No labels provided")

        # Build labels DataFrame
        rows = []
        for rec in label_records:
            pair_id = rec.get("pair_id", "")
            label = rec.get("label", "")
            if not pair_id or not label:
                continue
            # Parse pair_id back to complaint_id and petition_id
            parts = str(pair_id).split("__", 1)
            rows.append({
                "complaint_id": parts[0] if len(parts) > 0 else "",
                "petition_id": parts[1] if len(parts) > 1 else "",
                "pair_id": str(pair_id),
                "label": str(label),
                "remark": str(rec.get("remark", "")),
            })

        if not rows:
            raise HTTPException(status_code=400, detail="No valid labels")

        labels_df = pd.DataFrame(rows)

        # Save as labels dataset (reuses existing dataset upload mechanism)
        from .datasets import save_dataset_dataframe
        result = save_dataset_dataframe(task_id, "labels", labels_df)

        return {
            "status": "ok",
            "task_id": task_id,
            "saved": len(rows),
            "message": f"已保存 {len(rows)} 条标注",
        }

    # ============================================================
    # Match Pairs List (Feature 1)
    # ============================================================

    @app.get("/api/tasks/{task_id}/pairs")
    def api_list_pairs(
        task_id: int,
        page: int = Query(1, ge=1),
        page_size: int = Query(50, ge=1, le=200),
        sort_by: str = Query("event_similarity"),
        sort_order: str = Query("desc"),
        min_similarity: float = Query(0.0, ge=0.0, le=1.0),
        max_similarity: float = Query(1.0, ge=0.0, le=1.0),
        risk_level: str = Query(""),
        match_type: str = Query(""),
        domain: str = Query(""),
        q: str = Query(""),
    ) -> dict[str, Any]:
        """List match pairs with sorting, filtering, and pagination."""
        import pandas as pd
        from .domain_classifier import classify_domain

        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")

        output_dir = get_output_dir(task_id)
        path = output_dir / "inference_results.csv"
        if not path.exists():
            raise HTTPException(status_code=404, detail="no inference results; run inference first")

        try:
            df = pd.read_csv(path)
            # Only fillna for string columns; keep numeric as-is
            str_cols = df.select_dtypes(include=['object']).columns
            df[str_cols] = df[str_cols].fillna("")
            num_cols = df.select_dtypes(include=['number']).columns
            df[num_cols] = df[num_cols].fillna(0)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to read inference results: {e}")

        # Filters
        if "event_similarity" in df.columns:
            df = df[(df["event_similarity"] >= min_similarity) & (df["event_similarity"] <= max_similarity)]

        if risk_level and "risk_level" in df.columns:
            df = df[df["risk_level"] == risk_level]
        if match_type and "match_type" in df.columns:
            df = df[df["match_type"] == match_type]
        if q:
            text_mask = pd.Series(False, index=df.index)
            for col in ["complaint_text", "petition_content", "complaint_id", "petition_id"]:
                if col in df.columns:
                    text_mask |= df[col].astype(str).str.contains(q, na=False, case=False)
            df = df[text_mask]

        # Add domain column for filtering
        cat_col = next((c for c in ["petition_category", "内容分类"] if c in df.columns), None)
        if cat_col and cat_col in df.columns:
            df["domain"] = df[cat_col].apply(classify_domain)
        if domain and "domain" in df.columns:
            df = df[df["domain"] == domain]

        # Sort
        sort_cols = ["entity_similarity", "demand_similarity", "event_similarity",
                     "match_probability", "days_diff", "risk_level"]
        if sort_by in sort_cols and sort_by in df.columns:
            ascending = sort_order == "asc"
            df = df.sort_values(sort_by, ascending=ascending)

        # Paginate
        total = int(len(df))
        start = (page - 1) * page_size
        end = start + page_size
        page_df = df.iloc[start:end]

        # Build response
        cols = ["pair_id", "complaint_id", "petition_id", "entity_similarity",
                "demand_similarity", "event_similarity", "match_probability",
                "risk_level", "match_type", "days_diff", "company_match"]
        if "domain" in df.columns:
            cols.append("domain")
        available = [c for c in cols if c in page_df.columns]

        items = []
        for _, row in page_df.iterrows():
            item = {c: (round(float(row[c]), 4) if isinstance(row[c], (float, np.floating)) else str(row[c]))
                    for c in available}
            items.append(item)

        return {
            "items": items, "total": total, "page": page, "page_size": page_size,
            "total_pages": max(1, (total + page_size - 1) // page_size),
        }

    # ============================================================
    # Enhanced Report Generation (Features 2, 3, 4)
    # ============================================================

    @app.post("/api/tasks/{task_id}/report/async")
    def api_report_async(task_id: int, body: ReportGenerateRequest) -> dict:
        """Start async enhanced report generation."""
        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")

        from .progress import _report_progress
        with _async_lock:
            if task_id in _report_progress and _report_progress[task_id].get("stage") not in ("error", "done"):
                raise HTTPException(status_code=400, detail="报告生成正在进行中")
            _report_progress[task_id] = {"percent": 0, "stage": "queued", "message": "排队等待..."}
            thread = threading.Thread(
                target=_run_report_async,
            args=(task_id, body.threshold, body.pair_ids),
            daemon=True,
        )
        thread.start()
        return {"status": "ok", "task_id": task_id, "message": "报告生成已启动"}

    @app.get("/api/tasks/{task_id}/report/progress")
    def api_report_progress(task_id: int) -> dict[str, Any]:
        """Get report generation progress."""
        from .progress import get_report_progress, REPORT_STEP_ORDER, REPORT_STEP_LABELS

        progress = get_report_progress(task_id)
        if progress is None:
            return {
                "task_id": task_id, "percent": 0, "stage": "unknown",
                "message": "无进度信息", "logs": [],
                "steps": {s: {"status": "pending", "label": REPORT_STEP_LABELS.get(s, s)}
                          for s in REPORT_STEP_ORDER},
            }

        return {
            "task_id": task_id,
            "percent": progress.get("percent", 0),
            "stage": progress.get("stage", "unknown"),
            "table_idx": progress.get("table_idx", -1),
            "message": progress.get("message", ""),
            "logs": progress.get("logs", []),
            "steps": progress.get("steps", {}),
            "threshold": progress.get("threshold", 0.5),
            "pair_count": progress.get("pair_count", 0),
            "started_at": progress.get("started_at"),
            "finished_at": progress.get("finished_at"),
        }

    @app.get("/api/tasks/{task_id}/report/data/enhanced")
    def api_report_data_enhanced(task_id: int) -> dict[str, Any]:
        """Return enhanced 9-table report data."""
        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        try:
            return get_enhanced_report_data(task_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/tasks/{task_id}/report/table/{table_id}")
    def api_report_table(task_id: int, table_id: int,
        domain: str = Query(""),
    ) -> dict[str, Any]:
        """Get data for a specific report table with filtering."""
        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        try:
            data = get_enhanced_report_data(task_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        table_keys = [
            "conversion_rate", "time_to_petition", "complaint_counts",
            "age_distribution", "top_keywords", "registration_level",
            "resolution_rate", "repeat_visits", "repeat_level_changes",
        ]
        if table_id < 1 or table_id > 9:
            raise HTTPException(status_code=400, detail="table_id must be 1-9")

        key = table_keys[table_id - 1]
        table_data = data.get(key, [])

        # Filter by domain if applicable
        if domain and isinstance(table_data, list):
            table_data = [
                row for row in table_data
                if row.get("诉求类型", "") == domain or row.get("投诉类型", "") == domain
            ]

        return {"table_id": table_id, "data": table_data, "domains": list(
            set(row.get("诉求类型", row.get("投诉类型", "")) for row in (data.get(key, []) if isinstance(data.get(key), list) else []))
        )}

    # ============================================================
    # PDF Export (Feature 5)
    # ============================================================

    @app.get("/api/tasks/{task_id}/report/pdf")
    def api_report_pdf(task_id: int) -> dict:
        """Generate and return PDF report path."""
        from .report_pdf import generate_report_pdf as gen_pdf

        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        try:
            result = gen_pdf(task_id)
            return result
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/tasks/{task_id}/report/pdf/status")
    def api_report_pdf_status(task_id: int) -> dict:
        """Check if PDF report exists."""
        record = get_report_record(task_id)
        if record and record.get("pdf_path"):
            return {"status": "ready", "pdf_path": record["pdf_path"]}
        return {"status": "not_found"}

    # ============================================================
    # Model Evaluation (Feature 6)
    # ============================================================

    @app.get("/api/models/{model_name}/evaluation")
    def api_model_evaluation(model_name: str) -> dict[str, Any]:
        """Compute and return model evaluation metrics."""
        from .model_eval import evaluate_model as eval_model
        from .database import connect as db_connect

        # Find a task that has labeled data for this model
        with db_connect() as conn:
            # Find tasks with labels datasets
            rows = conn.execute(
                "SELECT task_id FROM datasets WHERE source_type='labels' ORDER BY task_id DESC LIMIT 1"
            ).fetchall()
            if not rows:
                return {"error": "没有找到包含标注数据的任务，请先上传标注数据"}

            task_id = int(rows[0]["task_id"])

        try:
            return eval_model(task_id)
        except Exception as exc:
            return {"error": str(exc)}

    @app.get("/api/tasks/{task_id}/model/evaluation")
    def api_task_model_evaluation(task_id: int) -> dict[str, Any]:
        """Evaluate the model associated with a specific task."""
        from .model_eval import evaluate_model as eval_model

        if get_task(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")
        try:
            return eval_model(task_id)
        except Exception as exc:
            return {"error": str(exc)}

    # ============================================================
    # Single Prediction (Feature 7)
    # ============================================================

    @app.post("/api/predict/single")
    def api_single_predict(body: SinglePredictRequest) -> dict:
        """Predict conversion probability for a single complaint text."""
        from .single_predict import predict_from_text

        try:
            return predict_from_text(body.complaint_text, model_name=body.model_name)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/predict/batch")
    def api_batch_predict(body: BatchPredictRequest) -> dict:
        """Batch predict for multiple complaints."""
        from .single_predict import predict_from_text

        results = []
        for req in body.complaints:
            try:
                results.append(predict_from_text(req.complaint_text, model_name=req.model_name))
            except Exception as exc:
                results.append({"error": str(exc)})
        return {"count": len(results), "results": results}

    # ============================================================
    # Domain Config (for frontend)
    # ============================================================

    @app.get("/api/domain-config")
    def api_domain_config() -> dict[str, Any]:
        """Return domain configuration for frontend use."""
        from .domain_classifier import get_domain_config
        return get_domain_config()

    @app.get("/labeling", response_class=HTMLResponse)
    def labeling_tool() -> str:
        """Serve the labeling tool HTML page."""
        labeling_path = PROJECT_ROOT / "code" / "04_labeling_tool.html"
        if not labeling_path.exists():
            raise HTTPException(status_code=404, detail="标注工具页面不存在")
        return labeling_path.read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (static_dir / "index.html").read_text(encoding="utf-8")

    return app


app = create_app()
