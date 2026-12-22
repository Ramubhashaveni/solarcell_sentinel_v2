# Changelog

## 2.0.0

### Detection
- Five-detector consensus: Isolation Forest, LOF (novelty), One-Class SVM, MLP autoencoder, robust covariance.
- Consensus percentile score and dynamic detector-agreement count.
- Graded physics/consistency rules with a continuous severity score.
- Transparent 0–100 review priority (consensus 30 %, rule severity 25 %, agreement 15 %, residual 12 %, process rarity 10 %, categorical rarity 8 %).
- Priority bands: Critical ≥ 75, High 55–74, Medium 35–54, Low < 35.
- Random Forest vs HistGradientBoosting PCE baselines on identical out-of-fold splits.

### Explanation and validation
- Occlusion-based per-record `top_drivers`.
- Weak-label metrics (average precision, ROC AUC, precision/recall/lift at budget).
- Detector Jaccard matrix, seed stability, consistency-feature ablation, contamination sensitivity.
- Saved validation tables and 14 figures.

### Operations
- `sentinel/scoring.py`: `SentinelBundle`, save/load, `score_new` with stored thresholds and `is_known` overlap check.
- `models/sentinel_bundle.joblib`: reusable bundle trained on the full dataset.
- `sentinel/review.py`: SQLite review store keyed by dataset fingerprint + source row.
- `results/review_queue.csv`: top 250 records by priority.

### Presentation
- 25-slide 16:9 detailed deck (`SolarCell_Sentinel_Presentation.pptx`) built from the full-run results.
- 25-slide plain-language deck (`SolarCell_Sentinel_Presentation_Simple.pptx`): one idea per slide, larger type, native shapes, speaker notes, PDF export.
- Real dashboard screenshots, 11 project figures, speaker notes on every slide, and a PDF export.

### Dashboard
- Rebuilt theme and eight tabs: Overview, Review queue, Explore, Model lab, Materials & process, Data quality, Score new data, About / method.
- Motion layer in `assets/style.css`: staggered KPI entrances, drifting hero gradient with a slow sheen, pulsing live dot, chart/dataframe fade-ins, hover lift on cards, buttons and tabs. Disabled under `prefers-reduced-motion`.
- CSS-only 3D layer: a slowly rotating perovskite-style unit cell in the hero (perspective, `preserve-3d`, orbiting faces and atoms with a glowing core), perspective card entrances, and a 3D tilt on KPI hover. The cell hides below 1360 px and freezes under `prefers-reduced-motion`.
- KPI cards, priority filters, detector-agreement filters, nearest-neighbour context.
- Persistent review form and CSV downloads.
- Live scoring from an upload or a 150-row demo.
- Regenerated `models/sentinel_bundle.joblib` with the project venv so it loads in a fresh process (fixes the NumPy BitGenerator pickle error in the Score new data tab).

### Project
- New `README.md`, `requirements.txt`, `requirements-dev.txt`, `pyproject.toml`, `Makefile`, `.streamlit/config.toml`.
- `tests/` with 17 checks including Streamlit `AppTest`.
- `build_report.py` rewritten for v2 and report regenerated.

### Compatibility
- Legacy `flag_iforest` retained alongside `flag_consensus`.
- Legacy summary keys such as `flagged_by_all_4_models` retained where meaningful.
- Original project preserved separately; v1 files are not overwritten.
