"""Leakage-safe multiclass classification models and evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import SVC

from backend.preprocessing import PreprocessedData


def run_classification(prep: PreprocessedData) -> dict[str, Any]:
    """Train Logistic Regression, Random Forest, and SVM on the shared leakage-safe split."""
    X_train = prep.X_train_transformed
    X_test = prep.X_test_transformed
    y_train = prep.y_train
    y_test = prep.y_test

    class_labels = sorted([int(c) for c in np.unique(np.concatenate([y_train, y_test]))])

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight="balanced"
        ),
        "SVM (RBF)": SVC(kernel="rbf", class_weight="balanced", random_state=42),
    }

    model_results: list[dict[str, Any]] = []
    rf_feature_importances: list[dict[str, Any]] = []

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        cm = confusion_matrix(y_test, y_pred, labels=class_labels).tolist()
        report = classification_report(
            y_test, y_pred, labels=class_labels, output_dict=True, zero_division=0
        )

        per_class = []
        for cls in class_labels:
            cls_key = str(cls)
            cls_metrics = report.get(cls_key, {})
            per_class.append(
                {
                    "class_code": cls,
                    "label": f"Class {cls}",
                    "precision": round(float(cls_metrics.get("precision", 0.0)), 4),
                    "recall": round(float(cls_metrics.get("recall", 0.0)), 4),
                    "f1_score": round(float(cls_metrics.get("f1-score", 0.0)), 4),
                    "support": int(cls_metrics.get("support", 0)),
                }
            )

        model_results.append(
            {
                "model": name,
                "accuracy": round(acc, 4),
                "precision_macro": round(prec_macro, 4),
                "recall_macro": round(rec_macro, 4),
                "f1_macro": round(f1_macro, 4),
                "f1_weighted": round(f1_weighted, 4),
                "confusion_matrix": cm,
                "per_class": per_class,
            }
        )

        if name == "Random Forest" and hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
            pairs = sorted(
                zip(prep.feature_names, importances),
                key=lambda x: float(x[1]),
                reverse=True,
            )
            rf_feature_importances = [
                {"feature": str(feat), "importance": round(float(imp), 4)}
                for feat, imp in pairs[:12]
            ]

    best_by_f1 = max(model_results, key=lambda m: m["f1_macro"])
    best_by_acc = max(model_results, key=lambda m: m["accuracy"])

    return {
        "class_labels": [f"Class {c}" for c in class_labels],
        "class_codes": class_labels,
        "split_info": prep.audit["split"],
        "models": model_results,
        "best_model_macro_f1": best_by_f1["model"],
        "best_model_accuracy": best_by_acc["model"],
        "rf_feature_importances": rf_feature_importances,
        "limitations": [
            "Severe class imbalance in stress_type means raw accuracy is dominated by the majority class; macro-averaged Precision, Recall, and F1 are reported alongside accuracy.",
            "Test-set support for minority classes (Class 0 and Class 2) is small, so per-class recall/precision can shift noticeably with small data changes.",
            "Numeric class codes (0, 1, 2) do not have verified clinical or diagnostic labels in the raw dataset; outputs are strictly academic.",
            "Models are trained on cross-sectional self-reported Likert scores and cannot infer causality or serve as medical screening.",
        ],
    }
