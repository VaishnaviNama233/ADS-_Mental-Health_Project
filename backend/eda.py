"""Exploratory Data Analysis (EDA) computations on the deduplicated dataset."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from backend.data_loader import TARGET_COLUMN
from backend.preprocessing import LIKERT_FEATURES, PreprocessedData


KEY_STRESS_FACTORS = [
    "sleep_problems",
    "anxiety_tension",
    "academic_overload",
    "restlessness",
    "heartbeat_palpitations",
    "irritability",
    "headaches",
    "sadness_low_mood",
]


def compute_eda(prep: PreprocessedData) -> dict[str, Any]:
    """Compute univariate, bivariate, correlation, and summary statistics from cleaned data."""
    df = prep.df_engineered
    df_clean = prep.df_clean

    # Univariate: Stress type distribution (numeric codes only; no fabricated labels)
    stress_counts = df_clean[TARGET_COLUMN].value_counts().sort_index()
    total_rows = len(df_clean)
    stress_distribution = [
        {
            "code": int(code),
            "label": f"Class {int(code)}",
            "count": int(cnt),
            "percentage": round((int(cnt) / total_rows) * 100, 2) if total_rows else 0.0,
        }
        for code, cnt in stress_counts.items()
    ]

    # Univariate: Gender distribution (numeric codes 0 / 1 only)
    gender_counts = df_clean["gender"].value_counts().sort_index()
    gender_distribution = [
        {
            "code": int(code),
            "label": f"Gender {int(code)}",
            "count": int(cnt),
            "percentage": round((int(cnt) / total_rows) * 100, 2) if total_rows else 0.0,
        }
        for code, cnt in gender_counts.items()
    ]

    # Univariate: Age histogram bins (excluding extreme outliers >= 90 in main bins + noting them)
    age_bins = [0, 17, 20, 23, 30, 45, 120]
    age_labels = ["<=17", "18-20", "21-23", "24-30", "31-45", "46+"]
    age_binned = pd.cut(df_clean["age"], bins=age_bins, labels=age_labels, include_lowest=True)
    age_hist = age_binned.value_counts().reindex(age_labels, fill_value=0)
    age_distribution = [
        {"bin": str(lbl), "count": int(cnt)} for lbl, cnt in age_hist.items()
    ]

    # Descriptive statistics table for all numeric columns
    desc = df_clean.describe().T
    descriptive_stats = []
    for col, row in desc.iterrows():
        descriptive_stats.append(
            {
                "column": str(col),
                "count": int(row["count"]),
                "mean": round(float(row["mean"]), 3),
                "std": round(float(row["std"]), 3),
                "min": round(float(row["min"]), 3),
                "p25": round(float(row["25%"]), 3),
                "median": round(float(row["50%"]), 3),
                "p75": round(float(row["75%"]), 3),
                "max": round(float(row["max"]), 3),
            }
        )

    # Bivariate: Gender vs Stress Type crosstab
    gender_vs_stress = pd.crosstab(df_clean["gender"], df_clean[TARGET_COLUMN]).sort_index()
    gender_stress_rows = []
    for g_code, row in gender_vs_stress.iterrows():
        entry = {"gender": f"Gender {int(g_code)}", "code": int(g_code)}
        for s_code in sorted(df_clean[TARGET_COLUMN].unique()):
            entry[f"class_{int(s_code)}"] = int(row.get(s_code, 0))
        gender_stress_rows.append(entry)

    # Bivariate: Key factor means by stress_type
    avail_factors = [f for f in KEY_STRESS_FACTORS if f in df_clean.columns]
    grouped_means = df_clean.groupby(TARGET_COLUMN)[avail_factors].mean().round(3)
    factor_means_by_class = {}
    for s_code, row in grouped_means.iterrows():
        factor_means_by_class[f"Class {int(s_code)}"] = {
            col: float(row[col]) for col in avail_factors
        }

    # Bivariate: Sleep problems & Academic overload distributions by stress_type
    sleep_by_stress = _likert_crosstab(df_clean, "sleep_problems", TARGET_COLUMN)
    overload_by_stress = _likert_crosstab(df_clean, "academic_overload", TARGET_COLUMN)

    # Correlation analysis
    corr_matrix = df_clean.corr(numeric_only=True).round(3)
    target_corr = corr_matrix[TARGET_COLUMN].drop(labels=[TARGET_COLUMN])
    target_corr_sorted = target_corr.reindex(
        target_corr.abs().sort_values(ascending=False).index
    )

    top_correlations_with_target = [
        {
            "feature": str(feat),
            "correlation": float(val),
            "abs_correlation": round(abs(float(val)), 3),
        }
        for feat, val in target_corr_sorted.items()
    ]

    # Top feature-feature pairs (excluding self and target)
    feat_corr = df_clean[[c for c in LIKERT_FEATURES if c in df_clean.columns]].corr().round(3)
    pair_rows = []
    cols = list(feat_corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(feat_corr.iloc[i, j])
            pair_rows.append(
                {
                    "feature_a": cols[i],
                    "feature_b": cols[j],
                    "correlation": val,
                    "abs_correlation": round(abs(val), 3),
                }
            )
    pair_rows.sort(key=lambda x: x["abs_correlation"], reverse=True)

    # Compact correlation matrix for heatmap (top 12 features by |corr with target| + target)
    heatmap_cols = [item["feature"] for item in top_correlations_with_target[:11]] + [TARGET_COLUMN]
    heatmap_sub = corr_matrix.loc[heatmap_cols, heatmap_cols]
    correlation_heatmap = {
        "labels": [str(c) for c in heatmap_sub.columns],
        "matrix": [[float(v) for v in row] for row in heatmap_sub.values],
    }

    # Dynamic key observations (strictly derived from computed values)
    majority_item = max(stress_distribution, key=lambda x: x["count"])
    top_pos_or_neg = top_correlations_with_target[:4]
    top_corr_names = ", ".join(
        f"{item['feature']} ({item['correlation']:+.3f})" for item in top_pos_or_neg
    )

    observations = [
        (
            f"Class {majority_item['code']} is the majority target category with "
            f"{majority_item['count']} of {total_rows} deduplicated records ({majority_item['percentage']}%)."
        ),
        (
            f"Top linear correlations with '{TARGET_COLUMN}' (by magnitude) are: {top_corr_names}."
        ),
        (
            f"Mean respondent age is {round(float(df_clean['age'].mean()), 2)} years "
            f"(median {round(float(df_clean['age'].median()), 1)}, range {int(df_clean['age'].min())}–{int(df_clean['age'].max())})."
        ),
        (
            f"Engineered composite means (1–5 scale): symptom burden = {round(float(df['symptom_burden_mean'].mean()), 3)}, "
            f"stressor load = {round(float(df['stressor_load_mean'].mean()), 3)}."
        ),
    ]

    return {
        "total_unique_rows": total_rows,
        "stress_distribution": stress_distribution,
        "gender_distribution": gender_distribution,
        "age_distribution": age_distribution,
        "descriptive_stats": descriptive_stats,
        "gender_vs_stress": gender_stress_rows,
        "factor_means_by_class": {
            "factors": avail_factors,
            "series": factor_means_by_class,
        },
        "sleep_by_stress": sleep_by_stress,
        "overload_by_stress": overload_by_stress,
        "top_correlations_with_target": top_correlations_with_target,
        "top_feature_pairs": pair_rows[:10],
        "correlation_heatmap": correlation_heatmap,
        "observations": observations,
        "label_note": (
            "Raw dataset encodes gender (0, 1) and stress_type (0, 1, 2) numerically without text labels; "
            "numeric class codes are preserved without fabricating semantic names."
        ),
    }


def _likert_crosstab(df: pd.DataFrame, feature: str, target: str) -> dict[str, Any]:
    if feature not in df.columns:
        return {"scores": [], "series": {}}
    ct = pd.crosstab(df[feature], df[target]).sort_index()
    scores = [int(s) for s in ct.index]
    series = {}
    for cls in sorted(df[target].unique()):
        series[f"Class {int(cls)}"] = [int(ct.loc[s, cls]) if cls in ct.columns else 0 for s in scores]
    return {"scores": scores, "series": series}
