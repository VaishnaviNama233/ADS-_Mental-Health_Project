"""K-Means clustering, Elbow curve, PCA 2D projection, and persona summaries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from backend.data_loader import TARGET_COLUMN
from backend.preprocessing import LIKERT_FEATURES, PreprocessedData


def run_clustering(prep: PreprocessedData, n_clusters: int = 3) -> dict[str, Any]:
    """Run Elbow analysis, K-Means (K=3), PCA 2D projection, and cluster profiling."""
    df = prep.df_clean.copy()
    cluster_features = [c for c in LIKERT_FEATURES if c in df.columns]
    if len(cluster_features) < 2:
        cluster_features = [c for c in prep.feature_names if c not in {"gender", "age"}]

    X_raw = df[cluster_features].copy()
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X_raw)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    # Elbow curve for K = 1..10 (bounded by sample count)
    max_k = min(10, len(df) - 1)
    elbow_curve = []
    for k in range(1, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        elbow_curve.append({"k": k, "wcss": round(float(km.inertia_), 2)})

    k_opt = min(n_clusters, max(2, len(df) - 1))
    kmeans = KMeans(n_clusters=k_opt, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    df["Cluster"] = clusters

    sil_score = round(float(silhouette_score(X_scaled, clusters)), 4)

    # 2D PCA projection for visualization
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    explained_var = [round(float(v) * 100, 2) for v in pca.explained_variance_ratio_]

    pca_points = [
        {
            "x": round(float(X_pca[i, 0]), 4),
            "y": round(float(X_pca[i, 1]), 4),
            "cluster": int(clusters[i]),
            "stress_type": int(df[TARGET_COLUMN].iloc[i]),
        }
        for i in range(len(df))
    ]

    # Cluster profiles & overall burden ranking (data-driven persona labels)
    profile_means = df.groupby("Cluster")[cluster_features].mean().round(3)
    overall_means = profile_means.mean(axis=1).sort_values()
    ranked_clusters = list(overall_means.index)

    tier_names = [
        "Lower Symptom & Stressor Burden",
        "Moderate / Mixed Stress Profile",
        "Elevated Symptom & Stressor Burden",
    ]
    cluster_personas: dict[int, str] = {}
    for rank_idx, cid in enumerate(ranked_clusters):
        if rank_idx < len(tier_names) and len(ranked_clusters) == 3:
            cluster_personas[int(cid)] = tier_names[rank_idx]
        else:
            cluster_personas[int(cid)] = f"Stress Profile Tier {rank_idx + 1}"

    # Global feature means to find distinguishing indicators per cluster
    global_means = df[cluster_features].mean()

    cluster_summaries = []
    for cid in sorted(df["Cluster"].unique()):
        cid_int = int(cid)
        sub = df[df["Cluster"] == cid]
        count = int(len(sub))
        pct = round((count / len(df)) * 100, 2) if len(df) else 0.0
        c_means = profile_means.loc[cid]
        diffs = (c_means - global_means).sort_values(key=lambda s: s.abs(), ascending=False)
        top_distinguishing = [
            {
                "feature": str(feat),
                "cluster_mean": round(float(c_means[feat]), 2),
                "overall_mean": round(float(global_means[feat]), 2),
                "delta": round(float(c_means[feat] - global_means[feat]), 2),
            }
            for feat in diffs.index[:5]
        ]

        stress_breakdown = {
            f"Class {int(k)}": int(v)
            for k, v in sub[TARGET_COLUMN].value_counts().sort_index().items()
        }

        cluster_summaries.append(
            {
                "cluster_id": cid_int,
                "persona": cluster_personas[cid_int],
                "count": count,
                "percentage": pct,
                "overall_likert_mean": round(float(c_means.mean()), 3),
                "mean_age": round(float(sub["age"].mean()), 2) if "age" in sub.columns else None,
                "top_distinguishing_features": top_distinguishing,
                "stress_type_breakdown": stress_breakdown,
                "feature_means": {str(f): round(float(c_means[f]), 3) for f in cluster_features},
            }
        )

    # Crosstab Cluster vs stress_type (row-normalized proportions)
    ct_counts = pd.crosstab(df["Cluster"], df[TARGET_COLUMN]).sort_index()
    ct_props = pd.crosstab(df["Cluster"], df[TARGET_COLUMN], normalize="index").round(3).sort_index()
    crosstab_rows = []
    for cid in ct_counts.index:
        row_obj = {
            "cluster_id": int(cid),
            "persona": cluster_personas[int(cid)],
            "counts": {f"Class {int(c)}": int(ct_counts.loc[cid, c]) for c in ct_counts.columns},
            "proportions": {f"Class {int(c)}": float(ct_props.loc[cid, c]) for c in ct_props.columns},
        }
        crosstab_rows.append(row_obj)

    return {
        "n_clusters": k_opt,
        "features_used": cluster_features,
        "silhouette_score": sil_score,
        "pca_explained_variance_pct": explained_var,
        "elbow_curve": elbow_curve,
        "pca_points": pca_points,
        "cluster_summaries": cluster_summaries,
        "cluster_vs_stress_crosstab": crosstab_rows,
        "limitations": [
            f"Silhouette score ({sil_score}) is relatively low, indicating that respondents form overlapping, continuous stress profiles rather than sharply separated clusters.",
            f"2D PCA projection explains {round(sum(explained_var), 2)}% of total variance across {len(cluster_features)} scaled indicators, so 2D plots simplify higher-dimensional distances.",
            "K-Means assumes spherical, equal-variance clusters in standardized Euclidean space and is sensitive to ordinal Likert scaling.",
            "Cluster personas summarize relative questionnaire burden and are not clinical diagnoses.",
        ],
    }
