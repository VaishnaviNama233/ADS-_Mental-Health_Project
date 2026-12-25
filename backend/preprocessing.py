"""Leakage-safe data preprocessing, auditing, feature engineering, and train/test splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.data_loader import DatasetError, TARGET_COLUMN


SYMPTOM_FEATURES = [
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
    "weight_changes",
]

STRESSOR_FEATURES = [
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
]

LIKERT_FEATURES = SYMPTOM_FEATURES + STRESSOR_FEATURES


@dataclass
class PreprocessedData:
    """Container for cleaned data, audit report, and leakage-safe train/test split."""

    df_raw: pd.DataFrame
    df_clean: pd.DataFrame
    df_engineered: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_transformed: np.ndarray
    X_test_transformed: np.ndarray
    preprocessor: ColumnTransformer
    feature_names: list[str]
    audit: dict[str, Any]


def run_preprocessing(df_raw: pd.DataFrame) -> PreprocessedData:
    """Deduplicate, audit missing/outliers, engineer row-wise composites, and split without leakage."""
    raw_rows, raw_cols = df_raw.shape
    df = df_raw.copy()

    # Defensive whitespace stripping for any string/object columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()

    # Missingness audit before deduplication
    missing_raw_per_col = {str(k): int(v) for k, v in df.isna().sum().items()}
    total_missing_raw = int(df.isna().sum().sum())
    rows_with_missing_raw = int(df.isna().any(axis=1).sum())

    # Exact duplicate removal
    exact_duplicates = int(df.duplicated().sum())
    df_clean = df.drop_duplicates().reset_index(drop=True)

    # Drop rows with missing target
    missing_target_rows = int(df_clean[TARGET_COLUMN].isna().sum())
    if missing_target_rows > 0:
        df_clean = df_clean.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)

    # Coerce numeric columns safely
    numeric_conversion_nans = 0
    for col in df_clean.columns:
        if pd.api.types.is_numeric_dtype(df_clean[col]):
            continue
        converted = pd.to_numeric(df_clean[col], errors="coerce")
        if converted.isna().sum() == 0:
            df_clean[col] = converted
        else:
            numeric_conversion_nans += int(converted.isna().sum())

    # Ensure target is integer
    try:
        df_clean[TARGET_COLUMN] = df_clean[TARGET_COLUMN].astype(int)
    except Exception as exc:
        raise DatasetError(f"Target column '{TARGET_COLUMN}' must be integer-encoded: {exc}") from exc

    if len(df_clean) < 15:
        raise DatasetError(
            f"Too few unique rows ({len(df_clean)}) after deduplication for modeling."
        )
    if df_clean[TARGET_COLUMN].nunique() < 2:
        raise DatasetError(
            f"Target column '{TARGET_COLUMN}' has fewer than 2 classes after cleaning."
        )

    # Outlier & range audit (flagging, not silently deleting)
    age_series = pd.to_numeric(df_clean["age"], errors="coerce")
    age_non_positive = int((age_series <= 0).sum())
    age_impossible = int((age_series > 120).sum())
    age_extreme_outliers = int((age_series >= 90).sum())
    age_extreme_values = sorted(
        [int(v) for v in age_series[age_series >= 90].dropna().unique()]
    )

    likert_out_of_range: dict[str, int] = {}
    for col in LIKERT_FEATURES:
        if col in df_clean.columns:
            s = pd.to_numeric(df_clean[col], errors="coerce")
            bad = int(((s < 1) | (s > 5)).sum())
            if bad > 0:
                likert_out_of_range[col] = bad

    # Row-wise deterministic feature engineering (no target leakage)
    df_engineered = df_clean.copy()
    avail_symptoms = [c for c in SYMPTOM_FEATURES if c in df_engineered.columns]
    avail_stressors = [c for c in STRESSOR_FEATURES if c in df_engineered.columns]
    avail_likert = [c for c in LIKERT_FEATURES if c in df_engineered.columns]

    df_engineered["symptom_burden_mean"] = df_engineered[avail_symptoms].mean(axis=1).round(3)
    df_engineered["stressor_load_mean"] = df_engineered[avail_stressors].mean(axis=1).round(3)
    df_engineered["overall_likert_mean"] = df_engineered[avail_likert].mean(axis=1).round(3)

    # Prepare X and y (explicitly excluding target from X)
    feature_cols = [c for c in df_clean.columns if c != TARGET_COLUMN]
    X = df_clean[feature_cols].copy()
    y = df_clean[TARGET_COLUMN].copy()

    # Consistent stratified 80/20 split BEFORE any fitting
    min_class_count = int(y.value_counts().min())
    use_stratify = y if min_class_count >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=use_stratify
    )

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    # Fit strictly on X_train to prevent test-set leakage
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    raw_target_counts = {
        str(k): int(v) for k, v in df_raw[TARGET_COLUMN].value_counts().sort_index().items()
    }
    clean_target_counts = {
        str(k): int(v) for k, v in df_clean[TARGET_COLUMN].value_counts().sort_index().items()
    }

    audit = {
        "raw_shape": {"rows": int(raw_rows), "cols": int(raw_cols)},
        "cleaned_shape": {"rows": int(df_clean.shape[0]), "cols": int(df_clean.shape[1])},
        "exact_duplicates_removed": exact_duplicates,
        "duplicate_pct": round((exact_duplicates / raw_rows) * 100, 2) if raw_rows else 0.0,
        "missing_cells_raw": total_missing_raw,
        "rows_with_missing_raw": rows_with_missing_raw,
        "missing_target_rows_dropped": missing_target_rows,
        "missing_per_column_raw": missing_raw_per_col,
        "numeric_conversion_nans": numeric_conversion_nans,
        "outliers": {
            "age_min": int(age_series.min()),
            "age_median": float(age_series.median()),
            "age_max": int(age_series.max()),
            "age_non_positive_count": age_non_positive,
            "age_impossible_gt120_count": age_impossible,
            "age_extreme_gte90_count": age_extreme_outliers,
            "age_extreme_values": age_extreme_values,
            "likert_out_of_range": likert_out_of_range,
        },
        "target_distribution": {
            "raw": raw_target_counts,
            "cleaned": clean_target_counts,
        },
        "split": {
            "test_size": 0.2,
            "random_state": 42,
            "stratified": use_stratify is not None,
            "train_rows": int(X_train.shape[0]),
            "test_rows": int(X_test.shape[0]),
            "feature_count": int(X_train.shape[1]),
            "train_nans_after_transform": int(np.isnan(X_train_transformed).sum()),
            "test_nans_after_transform": int(np.isnan(X_test_transformed).sum()),
        },
        "engineered_features": [
            {
                "name": "symptom_burden_mean",
                "description": f"Row-wise mean across {len(avail_symptoms)} physical/psychological symptom items (1-5 scale).",
                "mean": round(float(df_engineered["symptom_burden_mean"].mean()), 3),
                "std": round(float(df_engineered["symptom_burden_mean"].std()), 3),
            },
            {
                "name": "stressor_load_mean",
                "description": f"Row-wise mean across {len(avail_stressors)} academic/environmental stressor items (1-5 scale).",
                "mean": round(float(df_engineered["stressor_load_mean"].mean()), 3),
                "std": round(float(df_engineered["stressor_load_mean"].std()), 3),
            },
            {
                "name": "overall_likert_mean",
                "description": f"Row-wise mean across all {len(avail_likert)} Likert indicators (1-5 scale).",
                "mean": round(float(df_engineered["overall_likert_mean"].mean()), 3),
                "std": round(float(df_engineered["overall_likert_mean"].std()), 3),
            },
        ],
        "leakage_prevention_notes": [
            f"Target column '{TARGET_COLUMN}' is explicitly excluded from feature matrix X before splitting.",
            "Exact duplicate rows are removed before train/test splitting to prevent identical records in both train and test.",
            "ColumnTransformer (SimpleImputer + StandardScaler) is fit strictly on X_train and applied via .transform() to X_test.",
        ],
    }

    return PreprocessedData(
        df_raw=df_raw,
        df_clean=df_clean,
        df_engineered=df_engineered,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        X_train_transformed=X_train_transformed,
        X_test_transformed=X_test_transformed,
        preprocessor=preprocessor,
        feature_names=feature_cols,
        audit=audit,
    )
