"""CRUD operations, validation, backups, and CSV<->XLSX synchronization."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
from typing import Any

import pandas as pd

from backend.data_loader import (
    DEFAULT_EXCEL_PATH,
    EXPECTED_COLUMNS,
    PII_EXACT_NAMES,
    PII_NAME_PATTERN,
    REPO_ROOT,
    TARGET_COLUMN,
    DatasetError,
    strip_pii_columns,
)
from backend.preprocessing import LIKERT_FEATURES


EDITABLE_CSV_DIR = REPO_ROOT / "data" / "csv_editable"
EDITABLE_CSV_PATH = EDITABLE_CSV_DIR / "stress_responses.csv"
BACKUP_DIR = REPO_ROOT / "data" / "backups"


class ValidationError(ValueError):
    """Raised when a record or CSV payload fails schema or range validation."""


def _timestamp_tag() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def _backup_file(path: Path, label: str) -> Path | None:
    """Create a timestamped backup of an existing file in data/backups/."""
    if not path.exists():
        return None
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    backup_name = f"{_timestamp_tag()}_{label}_{path.name}"
    dest = BACKUP_DIR / backup_name
    shutil.copy2(path, dest)
    return dest


def _check_pii_keys(keys: list[str]) -> list[str]:
    flagged: list[str] = []
    for k in keys:
        norm = str(k).strip().lower().replace(" ", "_").replace("-", "_")
        if norm in PII_EXACT_NAMES or PII_NAME_PATTERN.search(norm):
            flagged.append(str(k))
    return flagged


def validate_and_coerce_record(payload: dict[str, Any]) -> dict[str, int]:
    """Validate a single response dict against the 26-column schema and integer ranges."""
    if not isinstance(payload, dict):
        raise ValidationError("Request payload must be a JSON object.")

    pii_keys = _check_pii_keys(list(payload.keys()))
    if pii_keys:
        raise ValidationError(f"PII columns are not permitted: {pii_keys}")

    missing = [col for col in EXPECTED_COLUMNS if col not in payload]
    if missing:
        raise ValidationError(f"Missing required fields: {missing}")

    coerced: dict[str, int] = {}
    for col in EXPECTED_COLUMNS:
        raw_val = payload[col]
        if raw_val is None or str(raw_val).strip() == "":
            raise ValidationError(f"Field '{col}' cannot be empty.")
        try:
            num_float = float(raw_val)
            if not num_float.is_integer():
                raise ValueError("not an integer")
            val = int(num_float)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"Field '{col}' must be an integer (got {raw_val!r}).") from exc

        if col == "gender" and val not in {0, 1}:
            raise ValidationError(f"Field 'gender' must be 0 or 1 (got {val}).")
        elif col == "age" and not (1 <= val <= 120):
            raise ValidationError(f"Field 'age' must be between 1 and 120 (got {val}).")
        elif col in LIKERT_FEATURES and not (1 <= val <= 5):
            raise ValidationError(f"Field '{col}' must be between 1 and 5 (got {val}).")
        elif col == TARGET_COLUMN and val not in {0, 1, 2}:
            raise ValidationError(f"Field '{TARGET_COLUMN}' must be 0, 1, or 2 (got {val}).")

        coerced[col] = val

    return coerced


def _validate_dataframe(df: pd.DataFrame, source_label: str) -> tuple[pd.DataFrame, list[str]]:
    """Validate and normalize a DataFrame loaded from CSV or XLSX."""
    if df.empty:
        raise DatasetError(f"{source_label} is empty.")

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df, pii_removed = strip_pii_columns(df)

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DatasetError(f"{source_label} is missing required columns: {missing_cols}")

    df = df[EXPECTED_COLUMNS].copy()
    for col in EXPECTED_COLUMNS:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.isna().any():
            bad_count = int(converted.isna().sum())
            raise DatasetError(
                f"{source_label} has {bad_count} non-numeric or empty value(s) in '{col}'."
            )
        df[col] = converted.astype(int)

    if ((df["gender"] < 0) | (df["gender"] > 1)).any():
        raise DatasetError(f"{source_label} has invalid 'gender' values outside {{0, 1}}.")
    if ((df["age"] < 1) | (df["age"] > 120)).any():
        raise DatasetError(f"{source_label} has invalid 'age' values outside [1, 120].")
    for col in LIKERT_FEATURES:
        if ((df[col] < 1) | (df[col] > 5)).any():
            raise DatasetError(f"{source_label} has out-of-range values in '{col}' (expected 1-5).")
    if (~df[TARGET_COLUMN].isin([0, 1, 2])).any():
        raise DatasetError(f"{source_label} has invalid '{TARGET_COLUMN}' values outside {{0, 1, 2}}.")

    return df, pii_removed


def _write_both_targets(
    df: pd.DataFrame,
    excel_path: Path = DEFAULT_EXCEL_PATH,
    csv_path: Path = EDITABLE_CSV_PATH,
    backup_label: str = "edit",
) -> dict[str, Any]:
    """Back up existing files and atomically write both editable CSV (utf-8-sig) and XLSX."""
    _backup_file(excel_path, backup_label)
    _backup_file(csv_path, backup_label)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    excel_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    df.to_excel(excel_path, index=False, engine="openpyxl")

    return {
        "total_rows": int(len(df)),
        "csv_path": str(csv_path),
        "excel_path": str(excel_path),
    }


def _read_excel_raw(excel_path: Path = DEFAULT_EXCEL_PATH) -> pd.DataFrame:
    if not excel_path.exists():
        raise DatasetError(f"Single-source Excel file not found at '{excel_path}'.")
    try:
        df = pd.read_excel(excel_path, engine="openpyxl")
    except Exception as exc:
        raise DatasetError(f"Unable to read Excel file '{excel_path}': {exc}") from exc
    df_valid, _ = _validate_dataframe(df, excel_path.name)
    return df_valid


def list_records(
    page: int = 1,
    page_size: int = 15,
    search: str = "",
    excel_path: Path = DEFAULT_EXCEL_PATH,
) -> dict[str, Any]:
    """Return paginated, searchable records from stress_dataset.xlsx with 0-based row_idx."""
    df = _read_excel_raw(excel_path)
    df_indexed = df.copy()
    df_indexed.insert(0, "row_idx", df.index.astype(int))

    q = search.strip().lower()
    if q:
        mask = df_indexed.astype(str).apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
        df_filtered = df_indexed[mask]
    else:
        df_filtered = df_indexed

    total = int(len(df_filtered))
    page_size = max(1, min(int(page_size), 100))
    total_pages = max(1, (total + page_size - 1) // page_size)
    page = max(1, min(int(page), total_pages))

    start = (page - 1) * page_size
    end = start + page_size
    page_df = df_filtered.iloc[start:end]

    return {
        "total_rows_in_file": int(len(df)),
        "filtered_total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "columns": EXPECTED_COLUMNS,
        "records": page_df.to_dict(orient="records"),
        "csv_path": str(EDITABLE_CSV_PATH),
        "excel_path": str(excel_path),
    }


def add_record(
    payload: dict[str, Any],
    excel_path: Path = DEFAULT_EXCEL_PATH,
    csv_path: Path = EDITABLE_CSV_PATH,
) -> dict[str, Any]:
    """Validate and append a new response row to both editable CSV and XLSX."""
    record = validate_and_coerce_record(payload)
    df = _read_excel_raw(excel_path)
    df_new = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    meta = _write_both_targets(df_new, excel_path=excel_path, csv_path=csv_path, backup_label="add")
    meta["row_idx"] = int(len(df_new) - 1)
    meta["record"] = record
    return meta


def update_record(
    row_idx: int,
    payload: dict[str, Any],
    excel_path: Path = DEFAULT_EXCEL_PATH,
    csv_path: Path = EDITABLE_CSV_PATH,
) -> dict[str, Any]:
    """Validate and update an existing response row by 0-based index."""
    df = _read_excel_raw(excel_path)
    if row_idx < 0 or row_idx >= len(df):
        raise ValidationError(f"Row index {row_idx} is out of bounds (0..{len(df) - 1}).")

    record = validate_and_coerce_record(payload)
    for col, val in record.items():
        df.at[row_idx, col] = val

    meta = _write_both_targets(df, excel_path=excel_path, csv_path=csv_path, backup_label="update")
    meta["row_idx"] = int(row_idx)
    meta["record"] = record
    return meta


def delete_record(
    row_idx: int,
    excel_path: Path = DEFAULT_EXCEL_PATH,
    csv_path: Path = EDITABLE_CSV_PATH,
) -> dict[str, Any]:
    """Delete a response row by 0-based index from both editable CSV and XLSX."""
    df = _read_excel_raw(excel_path)
    if row_idx < 0 or row_idx >= len(df):
        raise ValidationError(f"Row index {row_idx} is out of bounds (0..{len(df) - 1}).")
    if len(df) <= 20:
        raise ValidationError("Cannot delete row: dataset must retain at least 20 rows.")

    deleted_row = df.iloc[row_idx].to_dict()
    df_new = df.drop(index=row_idx).reset_index(drop=True)
    meta = _write_both_targets(df_new, excel_path=excel_path, csv_path=csv_path, backup_label="delete")
    meta["deleted_row_idx"] = int(row_idx)
    meta["deleted_record"] = {k: int(v) for k, v in deleted_row.items()}
    return meta


def sync_csv_to_xlsx(
    csv_path: Path = EDITABLE_CSV_PATH,
    excel_path: Path = DEFAULT_EXCEL_PATH,
) -> dict[str, Any]:
    """Validate data/csv_editable/stress_responses.csv and sync it to data/raw/stress_dataset.xlsx."""
    if not csv_path.exists():
        raise DatasetError(f"Editable CSV not found at '{csv_path}'.")
    try:
        df_csv = pd.read_csv(csv_path, encoding="utf-8-sig")
    except Exception as exc:
        raise DatasetError(f"Failed to read editable CSV '{csv_path}': {exc}") from exc

    df_valid, pii_removed = _validate_dataframe(df_csv, csv_path.name)
    _backup_file(excel_path, "sync_to_xlsx")
    excel_path.parent.mkdir(parents=True, exist_ok=True)
    df_valid.to_excel(excel_path, index=False, engine="openpyxl")

    return {
        "direction": "csv_to_xlsx",
        "total_rows": int(len(df_valid)),
        "pii_columns_removed": pii_removed,
        "csv_path": str(csv_path),
        "excel_path": str(excel_path),
    }


def sync_xlsx_to_csv(
    excel_path: Path = DEFAULT_EXCEL_PATH,
    csv_path: Path = EDITABLE_CSV_PATH,
) -> dict[str, Any]:
    """Validate data/raw/stress_dataset.xlsx and export it to data/csv_editable/stress_responses.csv."""
    df_valid = _read_excel_raw(excel_path)
    _backup_file(csv_path, "sync_to_csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_valid.to_csv(csv_path, index=False, encoding="utf-8-sig")

    return {
        "direction": "xlsx_to_csv",
        "total_rows": int(len(df_valid)),
        "csv_path": str(csv_path),
        "excel_path": str(excel_path),
    }
