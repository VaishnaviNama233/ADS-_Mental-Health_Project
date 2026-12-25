"""Unified Flask application for Mental Health & Stress Prediction."""

from __future__ import annotations

from typing import Any

from flask import Flask, jsonify, render_template, request
import pandas as pd

from backend.classification import run_classification
from backend.clustering import run_clustering
from backend.data_loader import (
    DEFAULT_EXCEL_PATH,
    DatasetError,
    PipelineCache,
    load_data_dictionary,
)
from backend.dataset_editor import (
    ValidationError,
    add_record,
    delete_record,
    list_records,
    sync_csv_to_xlsx,
    update_record,
)
from backend.eda import compute_eda
from backend.preprocessing import run_preprocessing


ACADEMIC_DISCLAIMER = (
    "Academic & Non-Diagnostic Disclaimer: This application is an Applied Data Science "
    "research and educational prototype. All outputs, classifications, and cluster profiles "
    "are derived from self-reported survey indicators and must NOT be used for medical, "
    "clinical, or psychological diagnosis."
)


def _build_insights(
    prep_audit: dict[str, Any],
    eda: dict[str, Any],
    classification: dict[str, Any],
    clustering: dict[str, Any],
) -> dict[str, Any]:
    """Synthesize data-driven insights and recommendations from live pipeline outputs."""
    raw_rows = prep_audit["raw_shape"]["rows"]
    clean_rows = prep_audit["cleaned_shape"]["rows"]
    dups = prep_audit["exact_duplicates_removed"]
    dup_pct = prep_audit["duplicate_pct"]

    top_corrs = eda.get("top_correlations_with_target", [])[:3]
    top_corr_text = ", ".join(
        f"{c['feature']} (r={c['correlation']:+.3f})" for c in top_corrs
    )

    best_f1_model = max(classification["models"], key=lambda m: m["f1_macro"])
    top_rf_feats = [f["feature"] for f in classification.get("rf_feature_importances", [])[:3]]

    clusters_sorted = sorted(
        clustering["cluster_summaries"], key=lambda c: c["overall_likert_mean"]
    )
    highest_cluster = clusters_sorted[-1] if clusters_sorted else None
    lowest_cluster = clusters_sorted[0] if clusters_sorted else None

    key_findings = [
        {
            "title": "High Duplicate Rate Requires Pre-Split Deduplication",
            "detail": (
                f"Removed {dups} exact duplicate rows ({dup_pct}% of {raw_rows} raw records), "
                f"leaving {clean_rows} unique records. Without deduplication, identical records "
                "would leak across train/test splits and inflate model metrics."
            ),
        },
        {
            "title": "Strongest Linear Indicators of Stress Category",
            "detail": (
                f"Top Pearson correlations with stress_type (by magnitude): {top_corr_text}. "
                f"Random Forest top predictors: {', '.join(top_rf_feats)}."
            ),
        },
        {
            "title": "Classification Performance Under Class Imbalance",
            "detail": (
                f"{best_f1_model['model']} achieved the highest macro F1-score "
                f"({best_f1_model['f1_macro']:.3f}) with accuracy {best_f1_model['accuracy']:.3f} "
                f"using class_weight='balanced' and strictly train-fit scaling."
            ),
        },
        {
            "title": "Unsupervised Stress Burden Profiles (K=3)",
            "detail": (
                f"K-Means (silhouette={clustering['silhouette_score']:.3f}) segmented respondents into "
                f"{clustering['n_clusters']} overlapping profiles"
                + (
                    f", ranging from Cluster {lowest_cluster['cluster_id']} "
                    f"({lowest_cluster['persona']}, mean={lowest_cluster['overall_likert_mean']:.2f}) "
                    f"to Cluster {highest_cluster['cluster_id']} "
                    f"({highest_cluster['persona']}, mean={highest_cluster['overall_likert_mean']:.2f})."
                    if highest_cluster and lowest_cluster
                    else "."
                )
            ),
        },
    ]

    recommendations = [
        {
            "audience": "Institutional & Student Support",
            "action": (
                "Prioritize early, non-clinical check-ins and workload management around high-burden "
                "indicators (sleep problems, restlessness, academic overload, and anxiety tension)."
            ),
        },
        {
            "audience": "Data & Survey Design",
            "action": (
                "Document explicit text label mappings for encoded fields (gender and stress_type) "
                "and collect explicit role/occupation hours to distinguish students vs. working professionals."
            ),
        },
        {
            "audience": "Modeling & Evaluation",
            "action": (
                "Evaluate models using macro-averaged F1 and per-class recall rather than raw accuracy, "
                "and collect more balanced samples for minority stress categories (Class 0 and Class 2)."
            ),
        },
    ]

    return {
        "key_findings": key_findings,
        "recommendations": recommendations,
        "disclaimer": ACADEMIC_DISCLAIMER,
    }


def run_full_pipeline(df_raw: pd.DataFrame, file_meta: dict[str, Any]) -> dict[str, Any]:
    """Execute preprocessing, EDA, classification, and clustering on a fresh Excel load."""
    prep = run_preprocessing(df_raw)
    eda = compute_eda(prep)
    classification = run_classification(prep)
    clustering = run_clustering(prep, n_clusters=3)
    data_dictionary = load_data_dictionary()
    insights = _build_insights(prep.audit, eda, classification, clustering)

    overview = {
        "project_title": "Mental Health and Stress Prediction Among Working Professionals and Students",
        "disclaimer": ACADEMIC_DISCLAIMER,
        "raw_rows": prep.audit["raw_shape"]["rows"],
        "raw_cols": prep.audit["raw_shape"]["cols"],
        "cleaned_rows": prep.audit["cleaned_shape"]["rows"],
        "duplicates_removed": prep.audit["exact_duplicates_removed"],
        "duplicate_pct": prep.audit["duplicate_pct"],
        "missing_cells": prep.audit["missing_cells_raw"],
        "best_model": classification["best_model_macro_f1"],
        "best_model_f1": max(m["f1_macro"] for m in classification["models"]),
        "best_model_accuracy": max(m["accuracy"] for m in classification["models"]),
        "silhouette_score": clustering["silhouette_score"],
        "n_clusters": clustering["n_clusters"],
        "stress_distribution": eda["stress_distribution"],
    }

    return {
        "meta": file_meta,
        "overview": overview,
        "dataset_info": {
            "meta": file_meta,
            "data_dictionary": data_dictionary,
            "columns": list(prep.df_clean.columns),
            "dtypes": {str(c): str(dt) for c, dt in prep.df_clean.dtypes.items()},
            "sample_rows": prep.df_clean.head(8).to_dict(orient="records"),
        },
        "preprocessing": prep.audit,
        "eda": eda,
        "classification": classification,
        "clustering": clustering,
        "insights": insights,
    }


pipeline_cache = PipelineCache(excel_path=DEFAULT_EXCEL_PATH, pipeline_runner=run_full_pipeline)
app = Flask(__name__)


def _should_force_refresh() -> bool:
    return request.args.get("refresh", "").strip().lower() in {"1", "true", "yes"}


def _error_response(exc: DatasetError, status_code: int = 503):
    return (
        jsonify(
            {
                "status": "error",
                "error": str(exc),
                "source_path": str(DEFAULT_EXCEL_PATH),
                "disclaimer": ACADEMIC_DISCLAIMER,
            }
        ),
        status_code,
    )


@app.route("/")
def index():
    return render_template("index.html", disclaimer=ACADEMIC_DISCLAIMER)


@app.route("/api/overview")
def api_overview():
    try:
        state = pipeline_cache.get_state(force_refresh=_should_force_refresh())
    except DatasetError as exc:
        return _error_response(exc)
    return jsonify(
        {
            "status": "ok",
            "meta": state["meta"],
            "overview": state["overview"],
            "dataset_info": state["dataset_info"],
            "preprocessing": state["preprocessing"],
            "insights": state["insights"],
        }
    )


@app.route("/api/eda")
def api_eda():
    try:
        state = pipeline_cache.get_state(force_refresh=_should_force_refresh())
    except DatasetError as exc:
        return _error_response(exc)
    return jsonify({"status": "ok", "meta": state["meta"], "eda": state["eda"]})


@app.route("/api/classification")
def api_classification():
    try:
        state = pipeline_cache.get_state(force_refresh=_should_force_refresh())
    except DatasetError as exc:
        return _error_response(exc)
    return jsonify(
        {
            "status": "ok",
            "meta": state["meta"],
            "classification": state["classification"],
        }
    )


@app.route("/api/clustering")
def api_clustering():
    try:
        state = pipeline_cache.get_state(force_refresh=_should_force_refresh())
    except DatasetError as exc:
        return _error_response(exc)
    return jsonify(
        {
            "status": "ok",
            "meta": state["meta"],
            "clustering": state["clustering"],
        }
    )


@app.route("/api/refresh", methods=["POST", "GET"])
def api_refresh():
    try:
        state = pipeline_cache.get_state(force_refresh=True)
    except DatasetError as exc:
        return _error_response(exc)
    return jsonify(
        {
            "status": "ok",
            "message": "Dataset reloaded and all pipelines recomputed from stress_dataset.xlsx.",
            "meta": state["meta"],
            "overview": state["overview"],
        }
    )


@app.route("/api/records", methods=["GET"])
def api_list_records():
    try:
        page = request.args.get("page", default=1, type=int)
        page_size = request.args.get("page_size", default=15, type=int)
        search = request.args.get("search", default="", type=str)
        data = list_records(page=page, page_size=page_size, search=search)
        return jsonify({"status": "ok", **data})
    except DatasetError as exc:
        return _error_response(exc)


@app.route("/api/records", methods=["POST"])
def api_add_record():
    try:
        payload = request.get_json(silent=True)
        result = add_record(payload)
        state = pipeline_cache.get_state(force_refresh=True)
        return (
            jsonify(
                {
                    "status": "ok",
                    "message": f"Added response row #{result['row_idx']} and synced CSV + Excel.",
                    "edit": result,
                    "meta": state["meta"],
                    "overview": state["overview"],
                }
            ),
            201,
        )
    except ValidationError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400
    except DatasetError as exc:
        return _error_response(exc)


@app.route("/api/records/<int:row_idx>", methods=["PUT"])
def api_update_record(row_idx: int):
    try:
        payload = request.get_json(silent=True)
        result = update_record(row_idx, payload)
        state = pipeline_cache.get_state(force_refresh=True)
        return jsonify(
            {
                "status": "ok",
                "message": f"Updated response row #{row_idx} and synced CSV + Excel.",
                "edit": result,
                "meta": state["meta"],
                "overview": state["overview"],
            }
        )
    except ValidationError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400
    except DatasetError as exc:
        return _error_response(exc)


@app.route("/api/records/<int:row_idx>", methods=["DELETE"])
def api_delete_record(row_idx: int):
    try:
        result = delete_record(row_idx)
        state = pipeline_cache.get_state(force_refresh=True)
        return jsonify(
            {
                "status": "ok",
                "message": f"Deleted response row #{row_idx} and synced CSV + Excel.",
                "edit": result,
                "meta": state["meta"],
                "overview": state["overview"],
            }
        )
    except ValidationError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400
    except DatasetError as exc:
        return _error_response(exc)


@app.route("/api/sync-csv", methods=["POST"])
def api_sync_csv():
    try:
        sync_result = sync_csv_to_xlsx()
        state = pipeline_cache.get_state(force_refresh=True)
        return jsonify(
            {
                "status": "ok",
                "message": (
                    f"Synced {sync_result['total_rows']} rows from stress_responses.csv "
                    "to stress_dataset.xlsx and recomputed all pipelines."
                ),
                "sync": sync_result,
                "meta": state["meta"],
                "overview": state["overview"],
            }
        )
    except DatasetError as exc:
        return _error_response(exc)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
