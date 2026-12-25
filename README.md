# Mental Health and Stress Prediction Among Working Professionals and Students

Unified Applied Data Science (ADS) Flask web application integrating Exploratory Data Analysis (M1), Leakage-Safe Data Preprocessing (M2), Multiclass Classification (M3), and K-Means Clustering (M4) into a single reproducible pipeline backed by `data/raw/stress_dataset.xlsx`.

> **Non-Diagnostic Academic Disclaimer:** This application is an academic research and educational prototype. All metrics, classifications, and cluster profiles are derived from self-reported survey indicators and must **not** be used for medical, clinical, or psychological diagnosis.

---

## Architecture

```text
ADS-_Mental-Health_Project/
├── app.py                          # Unified Flask server (http://127.0.0.1:5000) & REST APIs
├── backend/
│   ├── data_loader.py              # Single-source Excel loader, mtime+SHA-256 change detection, PII guard
│   ├── preprocessing.py            # Deduplication, outlier/missing audit, feature engineering, train/test split
│   ├── eda.py                      # Univariate, bivariate, correlation matrix, statistical summaries
│   ├── classification.py           # Logistic Regression, Random Forest, RBF SVM on shared split
│   └── clustering.py               # Elbow WCSS (K=1..10), K-Means (K=3), PCA 2D projection, personas
├── templates/index.html            # 7-section unified dashboard UI
├── static/
│   ├── css/style.css               # Responsive light/dark theme styling
│   └── js/dashboard.js             # Chart.js visualizations & live refresh controller
├── data/
│   ├── raw/
│   │   ├── Stress Indicators Dataset for Mental Health Classification.csv  # Original raw CSV
│   │   └── stress_dataset.xlsx     # Single-source-of-truth Excel dataset
│   ├── csv_editable/
│   │   └── stress_responses.csv    # Excel-friendly UTF-8-SIG editable CSV
│   ├── backups/                    # Timestamped automatic backups on edits/sync
│   └── processed/
│       └── cleaned_stress_data.csv # Original M2 deduplicated CSV
├── scripts/
│   └── sync_dataset.py             # CLI to sync --to-xlsx or --to-csv
└── docs/
    ├── data_dictionary.csv         # Column definitions and roles
    ├── preprocessing_report.md     # M2 preprocessing audit report
    └── project_report.md           # Full unified project report
```

---

## Setup & Running Locally

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Sync / Export Single-Source Excel & Editable CSV
To edit data in Excel via CSV (`data/csv_editable/stress_responses.csv`, `utf-8-sig`) and sync to `data/raw/stress_dataset.xlsx`:
```bash
# Export Excel -> Editable CSV (utf-8-sig)
python scripts/sync_dataset.py --to-csv

# After editing data/csv_editable/stress_responses.csv in Excel, validate & sync -> Excel
python scripts/sync_dataset.py --to-xlsx
```

### 3. Run the Flask Application
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Unified 7-section interactive dashboard |
| `/api/overview` | `GET` | Overview KPIs, file metadata, data dictionary, preprocessing audit, and synthesized insights |
| `/api/eda` | `GET` | Univariate, bivariate, correlation matrix, and descriptive statistics |
| `/api/classification` | `GET` | Logistic Regression, Random Forest, and SVM evaluation metrics & confusion matrices |
| `/api/clustering` | `GET` | Elbow curve, K-Means (K=3) silhouette score, PCA 2D coordinates, and persona profiles |
| `/api/refresh` | `POST` / `GET` | Force-reloads `data/raw/stress_dataset.xlsx` and recomputes all pipelines |
| `/api/records` | `GET` / `POST` | List paginated/searchable rows or add a new validated response |
| `/api/records/<row_idx>` | `PUT` / `DELETE` | Update or remove a response row (syncs CSV + Excel with backup) |
| `/api/sync-csv` | `POST` | Validate `data/csv_editable/stress_responses.csv` -> `stress_dataset.xlsx` and refresh |

Append `?refresh=1` to any `/api/*` endpoint to force a fresh pipeline recomputation. Automatic `mtime` + `sha256` detection also triggers a full recomputation whenever `data/raw/stress_dataset.xlsx` changes on disk.
