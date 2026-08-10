from __future__ import annotations

import shutil
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from .config import get_upload_dir
from .database import upsert_dataset

REQUIRED_COLUMNS = {
    "complaint": ["工单编号", "投诉内容"],
    "petition": ["信访件编号", "投诉内容"],
    "labels": ["complaint_id", "petition_id", "label"],
}

ALLOWED_SUFFIXES = {".xlsx", ".xls", ".csv"}


def validate_columns(source_type: str, columns: list[str]) -> dict:
    required = REQUIRED_COLUMNS[source_type]
    missing = [column for column in required if column not in columns]
    return {
        "ok": not missing,
        "required_columns": required,
        "missing_required_columns": missing,
    }


def read_table_metadata(path: Path) -> tuple[list[str], int, int, list[str]]:
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, nrows=200)
        full_rows = sum(1 for _ in pd.read_csv(path, chunksize=10000))
        return ["CSV"], full_rows, len(df.columns), [str(col) for col in df.columns]

    excel = pd.ExcelFile(path)
    first_sheet = excel.sheet_names[0]
    df = pd.read_excel(excel, sheet_name=first_sheet)
    return excel.sheet_names, int(len(df)), int(len(df.columns)), [str(col) for col in df.columns]


def save_dataset_upload(task_id: int, source_type: str, filename: str, file_obj: BinaryIO) -> dict:
    if source_type not in {"complaint", "petition", "labels"}:
        raise ValueError("source_type must be complaint, petition, or labels")

    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError("only Excel or CSV files are supported")

    upload_dir = get_upload_dir(task_id)
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_path = upload_dir / f"{source_type}{suffix}"
    with stored_path.open("wb") as target:
        shutil.copyfileobj(file_obj, target)

    sheet_names, row_count, column_count, columns = read_table_metadata(stored_path)
    validation = validate_columns(source_type, columns)
    return upsert_dataset(
        task_id=task_id,
        source_type=source_type,
        original_filename=filename,
        stored_path=stored_path,
        sheet_names=sheet_names,
        row_count=row_count,
        column_count=column_count,
        columns=columns,
        validation=validation,
    )


def save_dataset_dataframe(task_id: int, source_type: str, df: pd.DataFrame) -> dict:
    """Save a DataFrame directly as a dataset (no file upload).

    Used by the labeling tool to persist labels directly from the frontend.
    """
    if source_type not in {"complaint", "petition", "labels"}:
        raise ValueError("source_type must be complaint, petition, or labels")

    upload_dir = get_upload_dir(task_id)
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_path = upload_dir / f"{source_type}.csv"
    df.to_csv(stored_path, index=False, encoding="utf-8-sig")

    columns = [str(c) for c in df.columns]
    validation = validate_columns(source_type, columns)
    return upsert_dataset(
        task_id=task_id,
        source_type=source_type,
        original_filename=f"{source_type}_from_labeling.csv",
        stored_path=stored_path,
        sheet_names=["CSV"],
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        columns=columns,
        validation=validation,
    )
