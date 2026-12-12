# Member 2: Data Preprocessing Report

**Project:** Mental Health and Stress Prediction Among Working Professionals and Students  
**Raw Dataset:** `data/raw/Stress Indicators Dataset for Mental Health Classification.csv` (Mendeley Data, Version 2, DOI: `10.17632/2gsjv8m7ch.2`)  
**Notebook:** [Data_Preprocessing.ipynb](file:///e:/Krishna%20Priya/Github/ADS-_Mental-Health_Project/M2-Preprocessing/Data_Preprocessing.ipynb)  
**Shared Output:** [cleaned_stress_data.csv](file:///e:/Krishna%20Priya/Github/ADS-_Mental-Health_Project/data/processed/cleaned_stress_data.csv)  

---

## 1. Original Dataset Dimensions & Schema
- **Original shape:** `2,000` rows × `26` columns (`25` features + `1` target column `stress_type`).
- **Data types:** All `26` columns are `int64` (already numerically encoded in the raw CSV).
- **Target column:** `stress_type` with 3 numeric classes (`0`, `1`, `2`). Note that the raw CSV does not include text label mappings for `gender` (`0`, `1`) or `stress_type` (`0`, `1`, `2`).

---

## 2. Read-Only Data Quality Audit Findings

### 2.1 Missing Values
- **Missing cells across all 26 columns:** `0`
- **Rows with any missing value:** `0`
- **Handling strategy:** No rows needed to be dropped for missing `stress_type`. For downstream ML pipelines, `SimpleImputer(strategy="median")` (numeric) and `SimpleImputer(strategy="most_frequent")` (nominal safeguard) are included and fit only on `X_train`.

### 2.2 Exact Duplicate Rows
- **Exact duplicates found:** `1,191` rows (`59.55%` of the 2,000 raw rows).
- **Handling strategy:** All `1,191` exact duplicate rows were removed using `drop_duplicates().reset_index(drop=True)` so repeated records do not bias EDA, cause train/test leakage in classification, or skew K-Means cluster centroids.
- **Rows remaining after deduplication:** `809` unique rows.

### 2.3 Categorical / String Consistency
- **String/object columns:** `0` found in the raw CSV.
- **Safeguard:** The notebook includes a defensive whitespace-stripping step for any `object`/`string` columns.

### 2.4 Numeric Range & Out-of-Range Checks
- **`age`:** Observed range `14` to `100` (median `19.0`). `0` non-positive (`<= 0`) or impossible (`> 120`) values were found. However, `5` raw rows (`3` deduplicated rows) have `age == 100`, which are flagged as extreme outliers rather than silently deleted.
- **23 Likert-scale items (`1–5`):** All 23 questionnaire columns were verified to lie strictly within `[1, 5]`, with `0` out-of-range values.
- **`gender`:** Strictly binary `{0, 1}`.

### 2.5 Target (`stress_type`) Distribution
| Class | Raw Count (2,000) | Raw % | Cleaned Count (809) | Cleaned % |
|---|---:|---:|---:|---:|
| `0` | 70 | 3.50% | 28 | 3.46% |
| `1` | 1,828 | 91.40% | 739 | 91.35% |
| `2` | 102 | 5.10% | 42 | 5.19% |

*(Class `1` is the majority class; downstream classification should account for class imbalance.)*

---

## 3. Encoding, Scaling & Data Leakage Prevention
- **Shared Cleaned Base (`data/processed/cleaned_stress_data.csv`):** Preserves ordinal `1–5` Likert scores in their original numeric order and preserves `stress_type` unmodified. No scaling or train/test-dependent imputation is baked into the shared CSV.
- **Downstream ML Pipeline Verification:**
  1. Split `X` and `y` first using `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)` → `X_train` `(647, 25)` and `X_test` `(162, 25)`.
  2. Fit `SimpleImputer(strategy="median")` + `StandardScaler()` (and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` for any nominal columns) **exclusively on `X_train`**.
  3. Apply `.transform()` to `X_test` without refitting, ensuring zero leakage of test-set statistics.

---

## 4. Final Cleaned Dataset Dimensions
- **Path:** `data/processed/cleaned_stress_data.csv`
- **Final shape:** `809` rows × `26` columns
- **Missing values:** `0`

---

## 5. Integration Instructions for Team Members

All team notebooks live in subfolders (`M1-EDA/`, `M3-Classification/`, `M4-Clustering/`), so load the shared cleaned dataset with:

```python
import pandas as pd

df = pd.read_csv("../data/processed/cleaned_stress_data.csv")
```

- **Member 1 (EDA):** Load `../data/processed/cleaned_stress_data.csv` directly. Note the `age == 100` extreme outliers (3 rows) and class imbalance in `stress_type` (`0`: 28, `1`: 739, `2`: 42).
- **Member 3 (Classification):** Load `../data/processed/cleaned_stress_data.csv`, split with `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` **before** fitting `StandardScaler` or handling class imbalance (e.g., `class_weight="balanced"` or resampling on `X_train` only).
- **Member 4 (K-Means Clustering):** Load `../data/processed/cleaned_stress_data.csv`, drop `stress_type` before fitting K-Means, and apply `StandardScaler` to the feature matrix before distance-based clustering.
