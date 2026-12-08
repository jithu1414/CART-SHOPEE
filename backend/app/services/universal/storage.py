import hashlib
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import DATASET_ARTIFACT_DIR, MAX_UPLOAD_MB, UPLOAD_DIR
from app.models.records import UniversalPrediction, UniversalTrainingRun, UploadedDataset
from app.services.universal.profiler import profile_dataframe
from app.services.universal.task_detector import detect_tasks

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def _sanitize_name(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "_", stem).strip()
    return cleaned[:160] or "uploaded_dataset"


def _read_dataframe_from_path(path: Path, ext: str, sheet_name: str | None = None) -> tuple[pd.DataFrame, str | None, list[str]]:
    if ext == ".csv":
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                df = pd.read_csv(path, encoding=encoding)
                return df, None, []
            except UnicodeDecodeError:
                continue
        raise ValueError("Unable to decode CSV file using UTF-8 or Latin-1.")

    if ext in {".xlsx", ".xls"}:
        excel = pd.ExcelFile(path, engine="openpyxl" if ext == ".xlsx" else None)
        sheets = list(excel.sheet_names)
        if not sheets:
            raise ValueError("Excel workbook contains no worksheets.")
        chosen_sheet = sheet_name if sheet_name in sheets else sheets[0]
        df = pd.read_excel(excel, sheet_name=chosen_sheet)
        return df, str(chosen_sheet), [str(s) for s in sheets]

    raise ValueError(f"Unsupported file format '{ext}'. Allowed formats: CSV, XLSX, XLS.")


def save_uploaded_dataset(
    db: Session,
    content: bytes,
    filename: str,
    display_name: str | None = None,
    sheet_name: str | None = None,
) -> UploadedDataset:
    if not filename:
        raise ValueError("Uploaded file must have a valid filename.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed types: .csv, .xlsx, .xls.")
    if not content:
        raise ValueError("Uploaded file is empty.")
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    if len(content) > max_bytes:
        raise ValueError(f"File exceeds maximum allowed size of {MAX_UPLOAD_MB} MB.")

    dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
    dataset_dir = UPLOAD_DIR / dataset_id
    artifact_dir = DATASET_ARTIFACT_DIR / dataset_id
    dataset_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    storage_path = dataset_dir / f"source{ext}"
    storage_path.write_bytes(content)

    try:
        df, chosen_sheet, available_sheets = _read_dataframe_from_path(storage_path, ext, sheet_name)
        # Drop completely unnamed empty columns from trailing commas/blank Excel columns
        df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed:\s*\d+$") | df.notna().any()]
        df.columns = [str(col).strip() or f"column_{idx}" for idx, col in enumerate(df.columns)]
        if df.empty or len(df) < 10:
            raise ValueError(f"Dataset must contain at least 10 rows (found {len(df)}).")
        if df.shape[1] < 1:
            raise ValueError("Dataset must contain at least 1 column.")
    except Exception:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        shutil.rmtree(artifact_dir, ignore_errors=True)
        raise

    sha256 = hashlib.sha256(content).hexdigest()
    profile = profile_dataframe(df)
    task_detection = detect_tasks(df, profile)
    excluded_defaults = list(profile.get("identifier_candidates", []))

    record = UploadedDataset(
        dataset_id=dataset_id,
        name=_sanitize_name(display_name or filename),
        original_filename=Path(filename).name[:240],
        file_format=ext.lstrip("."),
        file_size_bytes=len(content),
        storage_path=str(storage_path),
        artifact_dir=str(artifact_dir),
        sha256=sha256,
        row_count=int(len(df)),
        column_count=int(df.shape[1]),
        sheet_name=chosen_sheet,
        active_task=task_detection.get("suggested_task"),
        target_column=task_detection.get("suggested_target"),
        datetime_column=task_detection.get("suggested_datetime"),
        excluded_columns=excluded_defaults,
        config_json={"available_sheets": available_sheets},
        profile_json=profile,
        task_detection_json=task_detection,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_dataset_record(db: Session, dataset_id: str) -> UploadedDataset:
    record = db.query(UploadedDataset).filter_by(dataset_id=dataset_id).one_or_none()
    if record is None:
        raise KeyError(f"Dataset '{dataset_id}' not found.")
    return record


def load_dataset_frame(record: UploadedDataset) -> pd.DataFrame:
    path = Path(record.storage_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset source file is missing for '{record.dataset_id}'.")
    ext = f".{record.file_format.lower()}"
    df, _, _ = _read_dataframe_from_path(path, ext, record.sheet_name)
    df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed:\s*\d+$") | df.notna().any()]
    df.columns = [str(col).strip() or f"column_{idx}" for idx, col in enumerate(df.columns)]
    return df


def list_datasets(db: Session) -> list[dict[str, Any]]:
    rows = db.query(UploadedDataset).order_by(UploadedDataset.created_at.desc()).all()
    items = []
    for row in rows:
        active_run = None
        if row.active_run_id:
            active_run = (
                db.query(UniversalTrainingRun)
                .filter_by(dataset_id=row.dataset_id, run_id=row.active_run_id, status="completed")
                .one_or_none()
            )
        if active_run is None:
            active_run = (
                db.query(UniversalTrainingRun)
                .filter_by(dataset_id=row.dataset_id, status="completed")
                .order_by(UniversalTrainingRun.created_at.desc())
                .first()
            )
        latest_any = (
            db.query(UniversalTrainingRun)
            .filter_by(dataset_id=row.dataset_id)
            .order_by(UniversalTrainingRun.created_at.desc())
            .first()
        )
        items.append({
            "dataset_id": row.dataset_id,
            "name": row.name,
            "original_filename": row.original_filename,
            "file_format": row.file_format,
            "file_size_bytes": row.file_size_bytes,
            "row_count": row.row_count,
            "column_count": row.column_count,
            "sheet_name": row.sheet_name,
            "active_task": row.active_task,
            "target_column": row.target_column,
            "datetime_column": row.datetime_column,
            "excluded_columns": row.excluded_columns or [],
            "active_run_id": active_run.run_id if active_run else None,
            "trained": active_run is not None,
            "selected_model": active_run.selected_model if active_run else None,
            "latest_job_status": latest_any.status if latest_any else None,
            "created_at": row.created_at.isoformat(),
        })
    return items


def get_dataset_preview(record: UploadedDataset, limit: int = 50) -> dict[str, Any]:
    df = load_dataset_frame(record)
    sample = df.head(limit).copy()
    records = json.loads(sample.to_json(orient="records", date_format="iso", default_handler=str))
    return {
        "dataset_id": record.dataset_id,
        "name": record.name,
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "columns": [str(c) for c in df.columns],
        "rows": records,
    }


def delete_dataset(db: Session, dataset_id: str) -> None:
    record = get_dataset_record(db, dataset_id)
    storage_dir = Path(record.storage_path).parent
    artifact_dir = Path(record.artifact_dir)
    db.query(UniversalPrediction).filter_by(dataset_id=dataset_id).delete()
    db.query(UniversalTrainingRun).filter_by(dataset_id=dataset_id).delete()
    db.delete(record)
    db.commit()
    if storage_dir.exists():
        shutil.rmtree(storage_dir, ignore_errors=True)
    if artifact_dir.exists():
        shutil.rmtree(artifact_dir, ignore_errors=True)
