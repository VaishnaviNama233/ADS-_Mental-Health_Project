# Project Report: Mental Health and Stress Prediction Among Working Professionals and Students

## 1. Executive Summary
This Applied Data Science project unifies four team modules—Exploratory Data Analysis (M1), Data Preprocessing (M2), Multiclass Classification (M3), and K-Means Clustering (M4)—into a single, reproducible Python Flask web application (`app.py`) driven by `data/raw/stress_dataset.xlsx` as the single source of truth.

> **Non-Diagnostic Academic Disclaimer:** Outputs are strictly for academic demonstration and exploratory pattern analysis. They do not represent clinical or psychological diagnoses.

---

## 2. Repository Audit & Reconciliation
During integration, the existing notebooks and datasets were audited:
- **Raw Dataset:** `data/raw/Stress Indicators Dataset for Mental Health Classification.csv` contains `2,000` rows and `26` `int64` columns (`0` missing cells, `1,191` exact duplicate rows = `59.55%`, leaving `809` unique rows).
- **Notebook-vs-CSV Mismatches Resolved:**
  - M1 notebooks (`Member1_EDA_Mental_Health_Analysis-2.ipynb`, `Member1googlecolab.ipynb`) analyzed the raw 2,000-row CSV without deduplication and mapped `stress_type` to text labels (`Distress`, `Eustress`, `Other/Mixed`). Per `docs/data_dictionary.csv` and `docs/preprocessing_report.md`, the raw dataset provides only numeric codes (`0, 1, 2` for `stress_type`; `0, 1` for `gender`). The unified backend preserves numeric codes (`Class 0`, `Class 1`, `Class 2`) without fabricating unverified label meanings.
  - M4 had two notebook variants: one using the deduplicated 809-row dataset (`notebooks_ads_aat_simrah.ipynb`) and a Colab copy loading the 2,000-row raw CSV (` notebooks_ads_aat_simrah. ipynb`). The unified backend uses the deduplicated dataset consistently across EDA, Classification, and Clustering.
  - Empty 2-byte stub notebooks (`EDA.ipynb`, `Classification_Models.ipynb`, `KMeans_Clustering.ipynb`) and original data files are preserved untouched.

---

## 3. Data Dictionary & Privacy Notes
- **Schema:** `25` input features (`gender`, `age`, and `23` ordinal `1–5` Likert-scale stress/symptom/academic/environment indicators) + `1` target (`stress_type` in `{0, 1, 2}`). Full column descriptions live in `docs/data_dictionary.csv`.
- **PII Guard (`backend/data_loader.py`):** On every Excel load, columns matching common PII identifiers (`name`, `email`, `phone`, `address`, `ssn`, `student_id`, `employee_id`, `dob`, etc.) are automatically stripped and logged in `pii_columns_removed`.
- **Single-Source Refresh:** `PipelineCache` tracks `mtime_ns` and `sha256` of `data/raw/stress_dataset.xlsx`. If the file is missing, unreadable, or invalid, the API returns HTTP `503` with a clear error message and never serves stale cached results as fresh.

---

## 4. Leakage-Safe Preprocessing & Modeling
1. **Deduplication:** Exact duplicates (`1,191` rows in the base dataset) are removed before any splitting so identical records cannot appear in both train and test sets.
2. **Outlier Audit:** `age == 100` (`3` deduplicated rows) is flagged in the audit report rather than silently deleted; all 23 Likert items are verified within `[1, 5]`.
3. **Feature Engineering:** Three row-wise, target-free composites (`symptom_burden_mean`, `stressor_load_mean`, `overall_likert_mean`) are computed for EDA and reporting.
4. **Leakage-Safe Split & Transform:** `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` runs *before* fitting `ColumnTransformer` (`SimpleImputer(strategy="median")` + `StandardScaler()`), which is fit strictly on `X_train` and applied via `.transform()` to `X_test`.
5. **Classification (`backend/classification.py`):** Logistic Regression, Random Forest (`n_estimators=100`), and RBF SVM are trained on the shared split with `class_weight="balanced"`.
6. **Clustering (`backend/clustering.py`):** K-Means (`K=3`, `random_state=42`, `n_init=10`) is fit on the 23 standardized Likert indicators, alongside an Elbow curve (`K=1..10`), 2D PCA projection, silhouette score, and `Cluster` vs. `stress_type` crosstab.

---

## 5. Model & Dataset Limitations
- **Class Imbalance:** `Class 1` accounts for ~91.35% of deduplicated records (`739 / 809`), while `Class 0` (`28`) and `Class 2` (`42`) are small minorities. Macro-averaged Precision, Recall, and F1 are therefore reported alongside Accuracy.
- **Low Cluster Separation:** The K-Means silhouette score (~`0.068`) reflects overlapping, continuous self-reported survey profiles rather than discrete clusters.
- **Scope & Representativeness:** Despite the project title, the dataset lacks an explicit occupation/role column distinguishing working professionals from students and skews toward college-aged respondents (median age `19.0`).
- **No Causal Inference:** Cross-sectional Likert correlations reflect associations only.
