"""Single-source-of-truth Excel data loader with change detection and PII guard."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import threading
from typing import Any, Callable

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXCEL_PATH = REPO_ROOT / "data" / "raw" / "stress_dataset.xlsx"
DEFAULT_RAW_CSV_PATH = (
    REPO_ROOT / "data" / "raw" / "Stress Indicators Dataset for Mental Health Classification.csv"
)
DATA_DICTIONARY_PATH = REPO_ROOT / "docs" / "data_dictionary.csv"

TARGET_COLUMN = "stress_type"

EXPECTED_COLUMNS = [
    "gender",
    "age",
    "stress_experience",
    "heartbeat_palpitations",
    "anxiety_tension",
    "sleep_problems",
    "restlessness",
    "headaches",
    "irritability",
    "concentration_problems",
    "sadness_low_mood",
    "health_issues",
    "loneliness_isolation",
    "academic_overload",
    "peer_competition",
    "relationship_stress",
    "professor_difficulties",
    "work_environment",
    "lack_relaxation_time",
    "home_environment",
    "low_academic_confidence",
    "subject_confidence",
    "academic_conflicts",
    "class_attendance",
    "weight_changes",
    "stress_type",
]

PII_EXACT_NAMES = {
    "name",
    "full_name",
    "first_name",
    "last_name",
    "email",
    "email_address",
    "e_mail",
    "phone",
    "phone_number",
    "mobile",
    "address",
    "street_address",
    "ssn",
    "aadhaar",
    "pan",
    "passport",
    "student_id",
    "employee_id",
    "user_id",
    "respondent_id",
    "ip_address",
    "dob",
    "date_of_birth",
    "birth_date",
}

PII_NAME_PATTERN = re.compile(
    r"(^|_)(name|email|phone|mobile|address|ssn|aadhaar|passport|student_id|employee_id|ip_addr)(_|$)",
    re.IGNORECASE,
)


class DatasetError(RuntimeError):
    """Raised when the single-source Excel dataset is missing, unreadable, or invalid."""


def _compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def strip_pii_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop any columns matching known PII names/patterns and return (clean_df, dropped_cols)."""
    dropped: list[str] = []
    for col in list(df.columns):
        col_norm = str(col).strip().lower().replace(" ", "_").replace("-", "_")
        if col_norm in PII_EXACT_NAMES or PII_NAME_PATTERN.search(col_norm):
            dropped.append(str(col))
    if dropped:
        df = df.drop(columns=dropped)
    return df, dropped


def load_data_dictionary(dict_path: Path = DATA_DICTIONARY_PATH) -> list[dict[str, str]]:
    """Load column descriptions from docs/data_dictionary.csv if present."""
    if not dict_path.exists():
        return []
    df_dict = pd.read_csv(dict_path)
    return df_dict.fillna("").to_dict(orient="records")


def export_csv_to_excel(
    csv_path: Path = DEFAULT_RAW_CSV_PATH,
    excel_path: Path = DEFAULT_EXCEL_PATH,
) -> Path:
    """Export the raw CSV dataset into the single-source-of-truth Excel file."""
    if not csv_path.exists():
        raise DatasetError(f"Source CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    excel_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(excel_path, index=False, engine="openpyxl")
    return excel_path


def load_excel_dataset(excel_path: Path = DEFAULT_EXCEL_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read and validate data/raw/stress_dataset.xlsx, stripping any PII columns."""
    if not excel_path.exists():
        raise DatasetError(
            f"Single-source Excel file not found at '{excel_path}'. "
            "Export or place stress_dataset.xlsx in data/raw/ and refresh."
        )
    if not excel_path.is_file():
        raise DatasetError(f"Dataset path is not a regular file: '{excel_path}'.")

    try:
        stat = excel_path.stat()
        sha256 = _compute_sha256(excel_path)
        df = pd.read_excel(excel_path, engine="openpyxl")
    except Exception as exc:
        raise DatasetError(f"Failed to read Excel dataset '{excel_path}': {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise DatasetError(f"Excel dataset '{excel_path}' is empty.")

    # Normalize column names by stripping surrounding whitespace only
    df.columns = [str(c).strip() for c in df.columns]
    df, pii_removed = strip_pii_columns(df)

    missing_required = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if TARGET_COLUMN not in df.columns:
        raise DatasetError(
            f"Required target column '{TARGET_COLUMN}' is missing from '{excel_path}'."
        )
    if missing_required:
        raise DatasetError(
            f"Excel dataset '{excel_path}' is missing expected columns: {missing_required}"
        )

    metadata = {
        "source_path": str(excel_path),
        "file_name": excel_path.name,
        "file_size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "mtime_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        "sha256": sha256,
        "pii_columns_removed": pii_removed,
    }
    return df, metadata


class PipelineCache:
    """Thread-safe cache that invalidates on Excel mtime/sha256 changes or manual refresh."""

    def __init__(
        self,
        excel_path: Path = DEFAULT_EXCEL_PATH,
        pipeline_runner: Callable[[pd.DataFrame, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.excel_path = excel_path
        self.pipeline_runner = pipeline_runner
        self._lock = threading.Lock()
        self._cached_mtime_ns: int | None = None
        self._cached_sha256: str | None = None
        self._cached_payload: dict[str, Any] | None = None

    def set_pipeline_runner(
        self, runner: Callable[[pd.DataFrame, dict[str, Any]], dict[str, Any]]
    ) -> None:
        with self._lock:
            self.pipeline_runner = runner
            self._cached_payload = None

    def invalidate(self) -> None:
        with self._lock:
            self._cached_mtime_ns = None
            self._cached_sha256 = None
            self._cached_payload = None

    def get_state(self, force_refresh: bool = False) -> dict[str, Any]:
        """Return fresh pipeline results, recomputing if Excel changed or force_refresh=True."""
        if self.pipeline_runner is None:
            raise RuntimeError("PipelineCache has no pipeline_runner configured.")

        with self._lock:
            if not self.excel_path.exists():
                self._cached_mtime_ns = None
                self._cached_sha256 = None
                self._cached_payload = None
                raise DatasetError(
                    f"Single-source Excel file not found at '{self.excel_path}'. "
                    "No stale cached results will be served."
                )

            try:
                stat = self.excel_path.stat()
                current_mtime_ns = int(stat.st_mtime_ns)
                current_sha256 = _compute_sha256(self.excel_path)
            except Exception as exc:
                self._cached_mtime_ns = None
                self._cached_sha256 = None
                self._cached_payload = None
                raise DatasetError(f"Unable to inspect '{self.excel_path}': {exc}") from exc

            file_changed = (
                self._cached_payload is None
                or self._cached_mtime_ns != current_mtime_ns
                or self._cached_sha256 != current_sha256
            )

            if not force_refresh and not file_changed and self._cached_payload is not None:
                return self._cached_payload

            try:
                df_raw, file_meta = load_excel_dataset(self.excel_path)
                refreshed_utc = datetime.now(tz=timezone.utc).isoformat()
                file_meta["last_refreshed_utc"] = refreshed_utc
                file_meta["refresh_reason"] = (
                    "manual_refresh"
                    if force_refresh and not file_changed
                    else ("initial_load" if self._cached_payload is None else "file_changed")
                )
                payload = self.pipeline_runner(df_raw, file_meta)
            except DatasetError:
                self._cached_mtime_ns = None
                self._cached_sha256 = None
                self._cached_payload = None
                raise
            except Exception as exc:
                self._cached_mtime_ns = None
                self._cached_sha256 = None
                self._cached_payload = None
                raise DatasetError(f"Pipeline execution failed: {exc}") from exc

            self._cached_mtime_ns = current_mtime_ns
            self._cached_sha256 = current_sha256
            self._cached_payload = payload
            return payload
