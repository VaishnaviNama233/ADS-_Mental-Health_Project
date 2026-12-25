/* Unified Dashboard Controller for Mental Health & Stress Prediction */

const state = {
  charts: {},
  overviewData: null,
  edaData: null,
  classificationData: null,
  clusteringData: null,
  recordsPage: 1,
  recordsTotalPages: 1,
  recordsSearch: "",
  recordsColumns: [],
  recordsCache: [],
  editingRowIdx: null,
};

const PALETTE = ["#2563eb", "#059669", "#d97706", "#dc2626", "#7c3aed", "#0891b2"];

function getThemeColors() {
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  return {
    text: isDark ? "#e2e8f0" : "#1e293b",
    grid: isDark ? "rgba(148, 163, 184, 0.16)" : "rgba(100, 116, 139, 0.15)",
  };
}

function destroyChart(id) {
  if (state.charts[id]) {
    state.charts[id].destroy();
    delete state.charts[id];
  }
}

function makeChart(canvasId, config) {
  destroyChart(canvasId);
  const el = document.getElementById(canvasId);
  if (!el || typeof Chart === "undefined") return;
  const theme = getThemeColors();
  config.options = config.options || {};
  config.options.responsive = true;
  config.options.maintainAspectRatio = false;
  config.options.plugins = config.options.plugins || {};
  config.options.plugins.legend = config.options.plugins.legend || {};
  config.options.plugins.legend.labels = { color: theme.text };

  if (config.options.scales) {
    Object.values(config.options.scales).forEach((axis) => {
      axis.ticks = { ...(axis.ticks || {}), color: theme.text };
      axis.grid = { ...(axis.grid || {}), color: theme.grid };
      if (axis.title) axis.title.color = theme.text;
    });
  }
  state.charts[canvasId] = new Chart(el.getContext("2d"), config);
}

function showError(msg) {
  document.getElementById("error-message").textContent = msg;
  document.getElementById("error-banner").classList.remove("hidden");
  document.getElementById("dashboard-content").classList.add("hidden");
}

function clearError() {
  document.getElementById("error-banner").classList.add("hidden");
  document.getElementById("dashboard-content").classList.remove("hidden");
}

function updateMetaHeader(meta) {
  if (!meta) return;
  document.getElementById("refresh-timestamp").textContent = meta.last_refreshed_utc || "—";
  document.getElementById("sidebar-source").textContent = meta.file_name || "stress_dataset.xlsx";
  document.getElementById("sidebar-sha").textContent = meta.sha256 ? meta.sha256.slice(0, 12) : "—";
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok || data.status === "error") {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

function renderKpis(containerId, items) {
  const el = document.getElementById(containerId);
  el.innerHTML = items
    .map(
      (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value">${k.value}</div>
        ${k.sub ? `<div class="kpi-sub">${k.sub}</div>` : ""}
      </div>`
    )
    .join("");
}

function renderOverviewAndDataset(payload) {
  const { overview, dataset_info, preprocessing, insights, meta } = payload;

  // 1. Overview KPIs
  renderKpis("overview-kpis", [
    { label: "Raw Records", value: overview.raw_rows.toLocaleString(), sub: `${overview.raw_cols} columns` },
    { label: "Unique Records", value: overview.cleaned_rows.toLocaleString(), sub: `${overview.duplicates_removed} duplicates removed` },
    { label: "Best Model (Macro F1)", value: overview.best_model, sub: `F1: ${overview.best_model_f1.toFixed(3)} | Acc: ${overview.best_model_accuracy.toFixed(3)}` },
    { label: "K-Means Clusters", value: `K = ${overview.n_clusters}`, sub: `Silhouette: ${overview.silhouette_score.toFixed(3)}` },
  ]);

  makeChart("chart-overview-stress", {
    type: "bar",
    data: {
      labels: overview.stress_distribution.map((d) => d.label),
      datasets: [
        {
          label: "Deduplicated Count",
          data: overview.stress_distribution.map((d) => d.count),
          backgroundColor: [PALETTE[3], PALETTE[0], PALETTE[2]],
        },
      ],
    },
    options: {
      scales: {
        x: { title: { display: true, text: "stress_type (numeric code)" } },
        y: { beginAtZero: true, title: { display: true, text: "Respondents" } },
      },
    },
  });

  const piiText =
    meta.pii_columns_removed && meta.pii_columns_removed.length > 0
      ? `Stripped ${meta.pii_columns_removed.length} PII column(s): ${meta.pii_columns_removed.join(", ")}`
      : "0 PII columns detected in current Excel file (PII guard active).";

  document.getElementById("overview-integrity-list").innerHTML = [
    `Single Source of Truth: <code>${meta.file_name}</code> (${meta.file_size_bytes.toLocaleString()} bytes).`,
    `Change Detection: mtime + SHA-256 (<code>${meta.sha256.slice(0, 16)}...</code>).`,
    piiText,
    `Missing cells in raw Excel: <strong>${overview.missing_cells}</strong>.`,
    `Leakage-safe 80/20 stratified split: ${preprocessing.split.train_rows} train / ${preprocessing.split.test_rows} test.`,
  ]
    .map((item) => `<li>${item}</li>`)
    .join("");

  // 2. Dataset Info
  renderKpis("dataset-meta-cards", [
    { label: "Source File", value: meta.file_name, sub: `Modified: ${meta.mtime_utc.slice(0, 19)}Z` },
    { label: "Columns", value: dataset_info.columns.length, sub: "All numeric indicators + target" },
    { label: "PII Columns Removed", value: meta.pii_columns_removed.length, sub: "Auto-stripped on load" },
    { label: "Refresh Trigger", value: meta.refresh_reason, sub: "mtime + sha256 verified" },
  ]);

  const cols = dataset_info.columns;
  const rows = dataset_info.sample_rows;
  document.getElementById("sample-rows-table").innerHTML = `
    <table>
      <thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>
      <tbody>
        ${rows.map((r) => `<tr>${cols.map((c) => `<td>${r[c]}</td>`).join("")}</tr>`).join("")}
      </tbody>
    </table>`;

  const dictRows = dataset_info.data_dictionary || [];
  document.getElementById("data-dict-table").innerHTML = `
    <table>
      <thead><tr><th>Column</th><th>Type</th><th>Role</th><th>Possible Values</th><th>Description</th></tr></thead>
      <tbody>
        ${dictRows
          .map(
            (d) => `
          <tr>
            <td><code>${d.column_name}</code></td>
            <td>${d.data_type}</td>
            <td>${d.role}</td>
            <td>${d.possible_values}</td>
            <td class="wrap">${d.description}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>`;

  // 3. Preprocessing
  renderKpis("prep-kpis", [
    { label: "Exact Duplicates Removed", value: preprocessing.exact_duplicates_removed.toLocaleString(), sub: `${preprocessing.duplicate_pct}% of raw rows` },
    { label: "Missing Target Dropped", value: preprocessing.missing_target_rows_dropped, sub: "After deduplication" },
    { label: "Age Extreme Outliers (>=90)", value: preprocessing.outliers.age_extreme_gte90_count, sub: `Values: ${preprocessing.outliers.age_extreme_values.join(", ") || "None"}` },
    { label: "Train / Test Split", value: `${preprocessing.split.train_rows} / ${preprocessing.split.test_rows}`, sub: "Stratified 80/20, fit on train only" },
  ]);

  const rawDist = preprocessing.target_distribution.raw;
  const clnDist = preprocessing.target_distribution.cleaned;
  const classKeys = Object.keys(clnDist).sort();
  makeChart("chart-prep-comparison", {
    type: "bar",
    data: {
      labels: classKeys.map((k) => `Class ${k}`),
      datasets: [
        { label: "Raw (with duplicates)", data: classKeys.map((k) => rawDist[k] || 0), backgroundColor: PALETTE[4] },
        { label: "Cleaned (deduplicated)", data: classKeys.map((k) => clnDist[k] || 0), backgroundColor: PALETTE[1] },
      ],
    },
    options: { scales: { y: { beginAtZero: true } } },
  });

  document.getElementById("prep-leakage-list").innerHTML = preprocessing.leakage_prevention_notes
    .map((n) => `<li>${n}</li>`)
    .join("");

  const out = preprocessing.outliers;
  document.getElementById("prep-outlier-summary").innerHTML = `
    <p class="muted-note">
      Age range: <strong>${out.age_min}–${out.age_max}</strong> (median ${out.age_median}).
      Non-positive: ${out.age_non_positive_count}, Impossible (&gt;120): ${out.age_impossible_gt120_count},
      Flagged (&ge;90): ${out.age_extreme_gte90_count}.
      Likert out-of-range items: ${Object.keys(out.likert_out_of_range).length}.
    </p>`;

  document.getElementById("engineered-features-table").innerHTML = `
    <table>
      <thead><tr><th>Feature</th><th>Mean</th><th>Std Dev</th><th>Description</th></tr></thead>
      <tbody>
        ${preprocessing.engineered_features
          .map(
            (f) => `
          <tr>
            <td><code>${f.name}</code></td>
            <td>${f.mean}</td>
            <td>${f.std}</td>
            <td class="wrap">${f.description}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>`;

  // 7. Insights & Recommendations
  document.getElementById("insights-findings-grid").innerHTML = insights.key_findings
    .map(
      (f) => `
      <div class="card">
        <h3>${f.title}</h3>
        <p>${f.detail}</p>
      </div>`
    )
    .join("");

  document.getElementById("insights-recommendations").innerHTML = `
    <table>
      <thead><tr><th>Focus Area</th><th>Recommendation</th></tr></thead>
      <tbody>
        ${insights.recommendations
          .map((r) => `<tr><td><strong>${r.audience}</strong></td><td class="wrap">${r.action}</td></tr>`)
          .join("")}
      </tbody>
    </table>`;
}

function renderEda(payload) {
  const eda = payload.eda;
  document.getElementById("eda-observations").innerHTML = eda.observations
    .map((o) => `<li>${o}</li>`)
    .join("");
  document.getElementById("eda-label-note").textContent = eda.label_note;

  makeChart("chart-eda-age", {
    type: "bar",
    data: {
      labels: eda.age_distribution.map((a) => a.bin),
      datasets: [{ label: "Respondents", data: eda.age_distribution.map((a) => a.count), backgroundColor: PALETTE[0] }],
    },
    options: { scales: { y: { beginAtZero: true } } },
  });

  const gRows = eda.gender_vs_stress;
  const classKeys = gRows.length
    ? Object.keys(gRows[0]).filter((k) => k.startsWith("class_"))
    : [];
  makeChart("chart-eda-gender-stress", {
    type: "bar",
    data: {
      labels: gRows.map((g) => g.gender),
      datasets: classKeys.map((ck, idx) => ({
        label: `Class ${ck.replace("class_", "")}`,
        data: gRows.map((g) => g[ck]),
        backgroundColor: PALETTE[idx % PALETTE.length],
      })),
    },
    options: { scales: { y: { beginAtZero: true } } },
  });

  const topCorrs = eda.top_correlations_with_target.slice(0, 10);
  makeChart("chart-eda-target-corr", {
    type: "bar",
    data: {
      labels: topCorrs.map((c) => c.feature),
      datasets: [
        {
          label: "Pearson r with stress_type",
          data: topCorrs.map((c) => c.correlation),
          backgroundColor: topCorrs.map((c) => (c.correlation >= 0 ? PALETTE[0] : PALETTE[3])),
        },
      ],
    },
    options: {
      indexAxis: "y",
      scales: { x: { min: -0.4, max: 0.4 } },
    },
  });

  const fm = eda.factor_means_by_class;
  const clsNames = Object.keys(fm.series);
  makeChart("chart-eda-factor-means", {
    type: "bar",
    data: {
      labels: fm.factors,
      datasets: clsNames.map((cn, idx) => ({
        label: cn,
        data: fm.factors.map((f) => fm.series[cn][f]),
        backgroundColor: PALETTE[idx % PALETTE.length],
      })),
    },
    options: { scales: { y: { beginAtZero: true, max: 5 } } },
  });

  renderLikertChart("chart-eda-sleep", eda.sleep_by_stress, "Sleep Problems (1-5)");
  renderLikertChart("chart-eda-overload", eda.overload_by_stress, "Academic Overload (1-5)");

  // Heatmap grid
  const hm = eda.correlation_heatmap;
  document.getElementById("eda-heatmap-grid").innerHTML = `
    <table>
      <thead><tr><th>Indicator</th>${hm.labels.map((l) => `<th>${l}</th>`).join("")}</tr></thead>
      <tbody>
        ${hm.matrix
          .map(
            (row, i) => `
          <tr>
            <th>${hm.labels[i]}</th>
            ${row
              .map((val) => {
                const alpha = Math.min(0.65, Math.abs(val) * 0.75);
                const bg = val >= 0 ? `rgba(37, 99, 235, ${alpha})` : `rgba(220, 38, 38, ${alpha})`;
                return `<td class="heatmap-cell" style="background:${bg}">${val.toFixed(2)}</td>`;
              })
              .join("")}
          </tr>`
          )
          .join("")}
      </tbody>
    </table>`;

  // Descriptive stats
  document.getElementById("eda-describe-table").innerHTML = `
    <table>
      <thead><tr><th>Column</th><th>Count</th><th>Mean</th><th>Std</th><th>Min</th><th>25%</th><th>Median</th><th>75%</th><th>Max</th></tr></thead>
      <tbody>
        ${eda.descriptive_stats
          .map(
            (s) => `
          <tr>
            <td><code>${s.column}</code></td>
            <td>${s.count}</td><td>${s.mean}</td><td>${s.std}</td>
            <td>${s.min}</td><td>${s.p25}</td><td>${s.median}</td><td>${s.p75}</td><td>${s.max}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>`;
}

function renderLikertChart(canvasId, dataObj, xTitle) {
  const seriesKeys = Object.keys(dataObj.series);
  makeChart(canvasId, {
    type: "bar",
    data: {
      labels: dataObj.scores,
      datasets: seriesKeys.map((k, idx) => ({
        label: k,
        data: dataObj.series[k],
        backgroundColor: PALETTE[idx % PALETTE.length],
      })),
    },
    options: {
      scales: {
        x: { title: { display: true, text: xTitle } },
        y: { beginAtZero: true },
      },
    },
  });
}

function renderClassification(payload) {
  const clf = payload.classification;
  renderKpis("clf-kpis", [
    { label: "Best Model (Macro F1)", value: clf.best_model_macro_f1, sub: "Recommended for imbalanced target" },
    { label: "Best Model (Accuracy)", value: clf.best_model_accuracy, sub: "Overall test accuracy" },
    { label: "Train / Test Rows", value: `${clf.split_info.train_rows} / ${clf.split_info.test_rows}`, sub: `${clf.split_info.feature_count} features` },
    { label: "Classes Evaluated", value: clf.class_labels.join(", "), sub: "class_weight='balanced'" },
  ]);

  makeChart("chart-clf-comparison", {
    type: "bar",
    data: {
      labels: clf.models.map((m) => m.model),
      datasets: [
        { label: "Accuracy", data: clf.models.map((m) => m.accuracy), backgroundColor: PALETTE[0] },
        { label: "Precision (Macro)", data: clf.models.map((m) => m.precision_macro), backgroundColor: PALETTE[1] },
        { label: "Recall (Macro)", data: clf.models.map((m) => m.recall_macro), backgroundColor: PALETTE[2] },
        { label: "F1 (Macro)", data: clf.models.map((m) => m.f1_macro), backgroundColor: PALETTE[4] },
      ],
    },
    options: { scales: { y: { beginAtZero: true, max: 1 } } },
  });

  const imps = clf.rf_feature_importances;
  makeChart("chart-clf-importance", {
    type: "bar",
    data: {
      labels: imps.map((i) => i.feature),
      datasets: [{ label: "RF Importance", data: imps.map((i) => i.importance), backgroundColor: PALETTE[1] }],
    },
    options: { indexAxis: "y" },
  });

  document.getElementById("clf-metrics-table").innerHTML = `
    <table>
      <thead><tr><th>Model</th><th>Accuracy</th><th>Precision (Macro)</th><th>Recall (Macro)</th><th>F1 (Macro)</th><th>F1 (Weighted)</th></tr></thead>
      <tbody>
        ${clf.models
          .map(
            (m) => `
          <tr>
            <td><strong>${m.model}</strong></td>
            <td>${m.accuracy.toFixed(4)}</td>
            <td>${m.precision_macro.toFixed(4)}</td>
            <td>${m.recall_macro.toFixed(4)}</td>
            <td>${m.f1_macro.toFixed(4)}</td>
            <td>${m.f1_weighted.toFixed(4)}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>`;

  document.getElementById("clf-confusion-matrices").innerHTML = clf.models
    .map(
      (m) => `
      <div class="cm-box">
        <h4>${m.model} &mdash; Confusion Matrix</h4>
        <table>
          <thead>
            <tr><th>Actual \\ Pred</th>${clf.class_labels.map((l) => `<th>${l}</th>`).join("")}</tr>
          </thead>
          <tbody>
            ${m.confusion_matrix
              .map(
                (row, rIdx) => `
              <tr>
                <th>${clf.class_labels[rIdx]}</th>
                ${row
                  .map(
                    (val, cIdx) =>
                      `<td class="cm-cell" style="background:${rIdx === cIdx ? "var(--accent-soft)" : "transparent"}">${val}</td>`
                  )
                  .join("")}
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>`
    )
    .join("");

  document.getElementById("clf-limitations").innerHTML = clf.limitations
    .map((l) => `<li>${l}</li>`)
    .join("");
}

function renderClustering(payload) {
  const clu = payload.clustering;
  renderKpis("cluster-kpis", [
    { label: "Clusters (K)", value: clu.n_clusters, sub: "KMeans (random_state=42)" },
    { label: "Silhouette Score", value: clu.silhouette_score.toFixed(4), sub: "Low separation = continuous profiles" },
    { label: "Features Clustered", value: clu.features_used.length, sub: "Standardized 1-5 Likert indicators" },
    { label: "PCA 2D Variance", value: `${(clu.pca_explained_variance_pct[0] + clu.pca_explained_variance_pct[1]).toFixed(1)}%`, sub: `PC1: ${clu.pca_explained_variance_pct[0]}%, PC2: ${clu.pca_explained_variance_pct[1]}%` },
  ]);

  makeChart("chart-cluster-elbow", {
    type: "line",
    data: {
      labels: clu.elbow_curve.map((e) => `K=${e.k}`),
      datasets: [
        {
          label: "WCSS (Inertia)",
          data: clu.elbow_curve.map((e) => e.wcss),
          borderColor: PALETTE[0],
          backgroundColor: PALETTE[0],
          tension: 0.2,
        },
      ],
    },
  });

  const clusterIds = [...new Set(clu.pca_points.map((p) => p.cluster))].sort();
  makeChart("chart-cluster-pca", {
    type: "scatter",
    data: {
      datasets: clusterIds.map((cid, idx) => ({
        label: `Cluster ${cid}`,
        data: clu.pca_points.filter((p) => p.cluster === cid).map((p) => ({ x: p.x, y: p.y })),
        backgroundColor: PALETTE[idx % PALETTE.length],
        pointRadius: 3.5,
      })),
    },
    options: {
      scales: {
        x: { title: { display: true, text: `PC1 (${clu.pca_explained_variance_pct[0]}%)` } },
        y: { title: { display: true, text: `PC2 (${clu.pca_explained_variance_pct[1]}%)` } },
      },
    },
  });

  document.getElementById("cluster-personas").innerHTML = clu.cluster_summaries
    .map(
      (c) => `
      <div class="persona-card">
        <h4>Cluster ${c.cluster_id}: ${c.persona}</h4>
        <p class="muted-note">Size: <strong>${c.count}</strong> (${c.percentage}%) &bull; Overall Likert Mean: <strong>${c.overall_likert_mean}</strong></p>
        <ul class="clean-list">
          ${c.top_distinguishing_features
            .map((f) => `<li><code>${f.feature}</code>: ${f.cluster_mean} (vs ${f.overall_mean}, ${f.delta >= 0 ? "+" : ""}${f.delta})</li>`)
            .join("")}
        </ul>
      </div>`
    )
    .join("");

  const ctRows = clu.cluster_vs_stress_crosstab;
  const clsCols = ctRows.length ? Object.keys(ctRows[0].counts) : [];
  document.getElementById("cluster-crosstab-table").innerHTML = `
    <table>
      <thead><tr><th>Cluster</th><th>Persona</th>${clsCols.map((c) => `<th>${c} (Count / Share)</th>`).join("")}</tr></thead>
      <tbody>
        ${ctRows
          .map(
            (r) => `
          <tr>
            <td>Cluster ${r.cluster_id}</td>
            <td>${r.persona}</td>
            ${clsCols.map((c) => `<td>${r.counts[c]} (${(r.proportions[c] * 100).toFixed(1)}%)</td>`).join("")}
          </tr>`
          )
          .join("")}
      </tbody>
    </table>`;

  document.getElementById("cluster-limitations").innerHTML = clu.limitations
    .map((l) => `<li>${l}</li>`)
    .join("");
}

async function loadAllSections(forceRefresh = false) {
  const btn = document.getElementById("refresh-btn");
  const btnText = document.getElementById("refresh-btn-text");
  btn.disabled = true;
  btnText.textContent = forceRefresh ? "Refreshing..." : "Loading...";

  try {
    if (forceRefresh) {
      await fetchJson("/api/refresh", { method: "POST" });
    }
    const [ov, eda, clf, clu] = await Promise.all([
      fetchJson("/api/overview"),
      fetchJson("/api/eda"),
      fetchJson("/api/classification"),
      fetchJson("/api/clustering"),
    ]);

    clearError();
    updateMetaHeader(ov.meta);
    state.overviewData = ov;
    state.edaData = eda;
    state.classificationData = clf;
    state.clusteringData = clu;

    renderOverviewAndDataset(ov);
    renderEda(eda);
    renderClassification(clf);
    renderClustering(clu);
    await loadRecords();
  } catch (err) {
    showError(err.message || "Failed to load pipeline results.");
  } finally {
    btn.disabled = false;
    btnText.textContent = "Refresh Data";
  }
}

async function loadRecords() {
  try {
    const params = new URLSearchParams({
      page: String(state.recordsPage),
      page_size: "12",
      search: state.recordsSearch,
    });
    const data = await fetchJson(`/api/records?${params.toString()}`);
    state.recordsColumns = data.columns || [];
    state.recordsCache = data.records || [];
    state.recordsPage = data.page;
    state.recordsTotalPages = data.total_pages;

    document.getElementById("records-count-label").textContent =
      `${data.filtered_total} matching of ${data.total_rows_in_file} Excel rows`;
    document.getElementById("records-page-label").textContent =
      `Page ${data.page} of ${data.total_pages}`;
    document.getElementById("records-prev-btn").disabled = data.page <= 1;
    document.getElementById("records-next-btn").disabled = data.page >= data.total_pages;

    const previewCols = [
      "row_idx",
      "gender",
      "age",
      "stress_experience",
      "sleep_problems",
      "anxiety_tension",
      "academic_overload",
      "stress_type",
    ];
    document.getElementById("manage-records-table").innerHTML = `
      <table>
        <thead>
          <tr>
            ${previewCols.map((c) => `<th>${c}</th>`).join("")}
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          ${state.recordsCache
            .map(
              (r) => `
            <tr>
              ${previewCols.map((c) => `<td>${r[c]}</td>`).join("")}
              <td>
                <button class="btn btn-secondary btn-sm" onclick="openEditModal(${r.row_idx})">Edit</button>
                <button class="btn btn-danger btn-sm" onclick="handleDeleteRecord(${r.row_idx})">Delete</button>
              </td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  } catch (err) {
    showError(err.message || "Failed to load records.");
  }
}

function buildRecordFormFields(record = null) {
  const cols = state.recordsColumns.length
    ? state.recordsColumns
    : [
        "gender", "age", "stress_experience", "heartbeat_palpitations", "anxiety_tension",
        "sleep_problems", "restlessness", "headaches", "irritability", "concentration_problems",
        "sadness_low_mood", "health_issues", "loneliness_isolation", "academic_overload",
        "peer_competition", "relationship_stress", "professor_difficulties", "work_environment",
        "lack_relaxation_time", "home_environment", "low_academic_confidence", "subject_confidence",
        "academic_conflicts", "class_attendance", "weight_changes", "stress_type",
      ];

  document.getElementById("record-form-fields").innerHTML = cols
    .map((col) => {
      let min = 1;
      let max = 5;
      let defVal = 3;
      if (col === "gender") {
        min = 0; max = 1; defVal = 0;
      } else if (col === "age") {
        min = 1; max = 120; defVal = 20;
      } else if (col === "stress_type") {
        min = 0; max = 2; defVal = 1;
      }
      const val = record && record[col] !== undefined ? record[col] : defVal;
      return `
        <div class="form-field">
          <label for="field-${col}">${col} (${min}-${max})</label>
          <input id="field-${col}" name="${col}" type="number" min="${min}" max="${max}" step="1" value="${val}" required />
        </div>`;
    })
    .join("");
}

window.openEditModal = function (rowIdx) {
  const rec = state.recordsCache.find((r) => r.row_idx === rowIdx);
  if (!rec) return;
  state.editingRowIdx = rowIdx;
  document.getElementById("record-modal-title").textContent = `Edit Response Row #${rowIdx}`;
  document.getElementById("record-modal-error").classList.add("hidden");
  buildRecordFormFields(rec);
  document.getElementById("record-modal").classList.remove("hidden");
};

function openAddModal() {
  state.editingRowIdx = null;
  document.getElementById("record-modal-title").textContent = "Add New Response";
  document.getElementById("record-modal-error").classList.add("hidden");
  buildRecordFormFields(null);
  document.getElementById("record-modal").classList.remove("hidden");
}

function closeRecordModal() {
  document.getElementById("record-modal").classList.add("hidden");
}

window.handleDeleteRecord = async function (rowIdx) {
  if (!window.confirm(`Delete row #${rowIdx} from both stress_responses.csv and stress_dataset.xlsx?`)) {
    return;
  }
  try {
    await fetchJson(`/api/records/${rowIdx}`, { method: "DELETE" });
    await loadAllSections(false);
  } catch (err) {
    showError(err.message || "Failed to delete record.");
  }
};

async function handleSyncCsv() {
  const btn = document.getElementById("sync-csv-btn");
  btn.disabled = true;
  btn.textContent = "Syncing...";
  try {
    await fetchJson("/api/sync-csv", { method: "POST" });
    await loadAllSections(false);
  } catch (err) {
    showError(err.message || "Failed to sync CSV to Excel.");
  } finally {
    btn.disabled = false;
    btn.textContent = "Sync CSV to Excel & Refresh";
  }
}

function setupNavigation() {
  const items = document.querySelectorAll(".nav-item");
  const sections = document.querySelectorAll(".section");
  const sidebar = document.getElementById("sidebar");

  items.forEach((btn) => {
    btn.addEventListener("click", () => {
      items.forEach((b) => b.classList.remove("active"));
      sections.forEach((s) => s.classList.remove("active"));
      btn.classList.add("active");
      const target = document.getElementById(`section-${btn.dataset.section}`);
      if (target) target.classList.add("active");
      sidebar.classList.remove("open");
    });
  });

  document.getElementById("menu-toggle").addEventListener("click", () => {
    sidebar.classList.toggle("open");
  });
}

function setupThemeToggle() {
  const saved = localStorage.getItem("ads_theme") || "light";
  document.documentElement.setAttribute("data-theme", saved);
  document.getElementById("theme-label").textContent = saved === "dark" ? "Light Mode" : "Dark Mode";

  document.getElementById("theme-toggle").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("ads_theme", next);
    document.getElementById("theme-label").textContent = next === "dark" ? "Light Mode" : "Dark Mode";

    if (state.overviewData) renderOverviewAndDataset(state.overviewData);
    if (state.edaData) renderEda(state.edaData);
    if (state.classificationData) renderClassification(state.classificationData);
    if (state.clusteringData) renderClustering(state.clusteringData);
  });
}

document.addEventListener("DOMContentLoaded", () => {
  setupNavigation();
  setupThemeToggle();
  document.getElementById("refresh-btn").addEventListener("click", () => loadAllSections(true));
  document.getElementById("retry-btn").addEventListener("click", () => loadAllSections(true));
  document.getElementById("sync-csv-btn").addEventListener("click", handleSyncCsv);
  document.getElementById("add-record-btn").addEventListener("click", openAddModal);
  document.getElementById("record-modal-close").addEventListener("click", closeRecordModal);
  document.getElementById("record-modal-cancel").addEventListener("click", closeRecordModal);

  document.getElementById("records-search-btn").addEventListener("click", () => {
    state.recordsSearch = document.getElementById("records-search").value;
    state.recordsPage = 1;
    loadRecords();
  });
  document.getElementById("records-prev-btn").addEventListener("click", () => {
    if (state.recordsPage > 1) {
      state.recordsPage -= 1;
      loadRecords();
    }
  });
  document.getElementById("records-next-btn").addEventListener("click", () => {
    if (state.recordsPage < state.recordsTotalPages) {
      state.recordsPage += 1;
      loadRecords();
    }
  });

  document.getElementById("record-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errBox = document.getElementById("record-modal-error");
    errBox.classList.add("hidden");
    const formData = new FormData(e.target);
    const payload = {};
    for (const [k, v] of formData.entries()) {
      payload[k] = Number(v);
    }
    const saveBtn = document.getElementById("record-modal-save");
    saveBtn.disabled = true;
    saveBtn.textContent = "Saving...";
    try {
      if (state.editingRowIdx !== null) {
        await fetchJson(`/api/records/${state.editingRowIdx}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      } else {
        await fetchJson("/api/records", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      }
      closeRecordModal();
      await loadAllSections(false);
    } catch (err) {
      errBox.textContent = err.message || "Validation failed.";
      errBox.classList.remove("hidden");
    } finally {
      saveBtn.disabled = false;
      saveBtn.textContent = "Save & Recompute";
    }
  });

  loadAllSections(false);
});
