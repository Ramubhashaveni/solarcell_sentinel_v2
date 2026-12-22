# SolarCell Sentinel v2

Anomaly detection and **review triage** for perovskite solar-cell experiment records.

The input is a 42,443-row × 30-column literature table of fabricated devices. The project cleans it, scores every
record with several unsupervised detectors, explains why each one is unusual, and turns the output into a ranked
review queue that a researcher can work through — with a dashboard, a regenerated report, and a saved model bundle
for scoring new CSV files.

> A flag is a **lead for a human to check**, not a verdict that a cell is defective.

---

## What is new in v2

| Area | v1 | v2 |
|---|---|---|
| Detection | Isolation Forest primary | **5-detector consensus** (Isolation Forest, LOF, One-Class SVM, autoencoder, robust covariance) |
| Decision | single model + top-N cut | consensus percentile + dynamic detector agreement |
| Triage | anomaly score only | transparent **0–100 review priority** with Critical / High / Medium / Low bands |
| Rules | binary flags | graded **rule severity** used by the priority score |
| PCE baseline | Random Forest | Random Forest **vs HistGradientBoosting** on identical folds |
| Explanations | robust-z reasons | robust-z reasons, rare attributes, **occlusion-based top drivers** |
| Validation | agreement + stability | + weak-label precision/recall/lift, ablation, budget curves, saved tables |
| New data | live re-fit in the app | **saved joblib bundle** with stored thresholds (`sentinel_bundle.joblib`) |
| Review | none | persistent **SQLite review log** (status, note, reviewer) |
| Dashboard | charts + filters | 8 workflow tabs incl. Review queue, Model lab, Data quality, Score new data |
| Report | DOCX | regenerated DOCX matching the v2 method and results |
| Presentation | — | 25-slide 16:9 deck with speaker notes (PPTX + PDF), plus a plain-language version |

The original project is untouched at `../_extract/solarcell_sentinel`.

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_pipeline.py        # ~1 min; writes results/, figures/, models/
streamlit run app.py          # dashboard
python build_report.py        # SolarCell_Sentinel_Report.docx
python build_presentation.py  # SolarCell_Sentinel_Presentation.pptx (detailed)
python build_presentation_simple.py  # SolarCell_Sentinel_Presentation_Simple.pptx (plain language)
pytest -q                     # 17 checks
```

Or with `make`:

```bash
make pipeline
make app
make report
make test
```

`make` auto-detects a local `.venv`, then the shared environment used on this machine
(`../_extract/solarcell_sentinel/.venv`), then `python3`. Activation is only required for the raw
`python` / `streamlit` commands:

```bash
source "/Users/ramu/Documents/Default Project/_extract/solarcell_sentinel/.venv/bin/activate"
```

### Pipeline options

```bash
python run_pipeline.py --contamination 0.01     # tighter review budget (1 %)
python run_pipeline.py --sample 5000            # quick demo on a subset
python run_pipeline.py --no-heavy --no-figures  # fast smoke test (Isolation Forest only)
python run_pipeline.py --data path/to/new.csv --output results_new
```

`--contamination` is a **review budget**, not an estimate of the true anomaly rate.

---

## Results snapshot (full run)

| Metric | Value |
|---|---|
| Raw rows | 42,443 |
| Exact duplicates removed | 1,364 |
| Scorable rows | 39,203 |
| Consensus flags @ 2 % | 785 |
| Rule violations among scored | 1,015 (32.6 % of flags also violate a rule) |
| Priority bands | 108 Critical · 564 High · 4,978 Medium · 33,553 Low |
| Anomaly types | 259 Suspect measurement · 214 Low/non-functional · 313 Unusual combination · 29 Outstanding performer |
| PCE baseline (Random Forest, out-of-fold) | R² 0.617 · MAE 2.39 pp |
| PCE baseline (HistGradientBoosting) | R² 0.550 · MAE 2.65 pp |
| Isolation Forest seed stability | 0.85 mean Jaccard |
| Full runtime | ~59 s on one CPU |

Validation deliberately uses **physics rules as noisy weak labels**. On that proxy, Isolation Forest has the best
average precision, while the consensus trades a little precision for coverage and stability — the right trade-off
for a review queue.

---

## Project layout

```text
solarcell_sentinel_v2/
├── data/Solar_Cell_data_set2.csv      input dataset
├── sentinel/
│   ├── config.py                      paths, limits, priority weights, palette
│   ├── preprocess.py                  load, inspect, clean, derive metrics, graded rules
│   ├── features.py                    electrical matrix, process encoder
│   ├── detect.py                      detectors, consensus, priority, PCE baselines, K-Means
│   ├── explain.py                     robust-z reasons, rare attributes, occlusion drivers
│   ├── evaluate.py                    weak-label metrics, Jaccard, budget curves, ablations
│   ├── scoring.py                     SentinelBundle, save/load, score_new()
│   ├── review.py                      SQLite ReviewStore
│   └── app_data.py                    dashboard loaders, filters, KPIs, neighbours
├── run_pipeline.py                    full orchestration
├── app.py                             Streamlit dashboard
├── build_report.py                    DOCX report builder
├── assets/style.css                   theme, motion and CSS-only 3D layer
├── tests/                             pytest suite (17 tests)
├── results/                           scores, flags, validation tables, review queue
├── figures/                           14 publication-style PNGs
├── models/sentinel_bundle.joblib      reusable scoring bundle (~87 MB)
├── SolarCell_Sentinel_Report.docx     generated report
├── SolarCell_Sentinel_Presentation.pptx  25-slide deck with speaker notes (detailed)
├── SolarCell_Sentinel_Presentation.pdf   PDF export of the detailed deck
├── SolarCell_Sentinel_Presentation_Simple.pptx  25-slide plain-language deck
└── SolarCell_Sentinel_Presentation_Simple.pdf   PDF export of the plain-language deck
```

---

## How the method works

### 1. Cleaning and features

- Exact duplicates removed; text-encoded thickness / anneal settings parsed; FF percentages rescaled.
- Missing Voc, Jsc, FF or PCE recovered from `PCE = Voc × Jsc × FF` only when physically plausible
  (`metric_derived` marks those rows).
- Electrical matrix: `Voc`, `Jsc`, `FF`, `PCE`, `log_consistency = ln(Voc·Jsc·FF / PCE)`.
  The consistency term detects impossible **combinations**, not just extreme single values.
- Process features: deposition steps, layer count, additives, quenching, encapsulation, missingness indicators,
  frequency-encoded categorical choices.

### 2. Physics rules

PCE > 33.7 % (single-junction Shockley–Queisser limit), Voc > 1.7 V or negative, Jsc > 35 mA/cm² or negative,
FF outside 0–1, and >20 % disagreement between reported PCE and Voc × Jsc × FF. Rules produce a continuous
**severity** score in addition to binary flags. Out-of-range values are kept — they are what the project is for.

### 3. Detectors and consensus

| Detector | Input | Score |
|---|---|---|
| Isolation Forest | electrical (5) | `-score_samples` |
| Local Outlier Factor (novelty) | robust-scaled electrical | `-decision_function` |
| One-Class SVM | robust-scaled electrical | `-decision_function` |
| Autoencoder (MLP 5-8-3-8-5) | robust-scaled electrical | reconstruction MSE |
| Robust covariance | robust-scaled electrical | `-score_samples` |
| Process-combination IF | frequency-encoded process | `-score_samples` |

All detector scores are converted to **percentile ranks 0–100**. The consensus is the mean rank across available
detectors, and the top `contamination` share is flagged. Fast mode (`--no-heavy`) works with fewer detectors.

### 4. Review priority (0–100)

| Component | Weight |
|---|---|
| Consensus rank | 30 % |
| Rule severity | 25 % |
| Detector agreement | 15 % |
| PCE residual extremity | 12 % |
| Process rarity | 10 % |
| Categorical rarity | 8 % |

Bands: **Critical ≥ 75**, **High 55–74**, **Medium 35–54**, **Low < 35**. The weights live in
`sentinel/detect.py` and can be changed without retraining.

### 5. Anomaly types

- **Suspect measurement** — a physics/consistency rule is violated.
- **Outstanding performer** — PCE far above the Random Forest expectation, consistent, no consensus trigger.
- **Low / non-functional** — flagged and PCE < 1 %.
- **Unusual combination** — flagged, plausible values, PCE ≥ 1 %.

### 6. Validation without labels

- weak-label metrics (average precision, ROC AUC, precision/recall/lift at the review budget)
- pairwise detector Jaccard overlap
- Isolation Forest seed stability (4 seeds)
- ablation with and without `log_consistency`
- contamination sensitivity (0.5 % → 10 %)
- out-of-fold PCE model comparison and residuals

All tables are written to `results/` so claims in the report are reproducible.

---

## Dashboard

`streamlit run app.py`

| Tab | Purpose |
|---|---|
| **Overview** | KPI cards, anomaly-type mix, priority distribution, top of queue |
| **Review queue** | priority-sorted records, reasons, drivers, nearest neighbours, persistent decision form |
| **Explore** | Voc–Jsc, FF–PCE, expected-vs-reported views with filters |
| **Model lab** | detector metrics, agreement matrix, stability, ablation, budget curves, score correlations |
| **Materials & process** | enrichment lift, process-unusual combinations, category drill-down |
| **Data quality** | missingness, cleaning audit, rule counts, unscorable reasons |
| **Score new data** | upload CSV or run a 150-row demo through the saved bundle |
| **About / method** | definitions, priority weights, limitations, file map |

Filters: anomaly type, architecture, composition family, PCE range, score, detector agreement and priority band.
The only writes are review decisions, stored in `results/reviews.sqlite`.

The hero includes a slowly rotating 3D perovskite-style unit cell, built entirely in CSS (`perspective` +
`preserve-3d`). KPI cards use a perspective entrance and tilt on hover; charts ease in with a shallow 3D tilt.
The cell is decorative, hides below 1100 px, and every animation is switched off under
`prefers-reduced-motion: reduce`.

### Score new data programmatically

```python
import pandas as pd
from sentinel import scoring

bundle = scoring.load_bundle("models/sentinel_bundle.joblib")
new = pd.read_csv("new_experiments.csv", low_memory=False)
scored = scoring.score_new(new, bundle)
scored.sort_values("review_priority", ascending=False).to_csv("new_scored.csv", index=False)
```

`score_new` applies the same cleaning, features, detectors, scaler and **stored thresholds**. It does not force a
new upload to a 2 % flag rate, and it marks rows already present in the training data (`is_known`).

---

## Report

`python build_report.py` regenerates `SolarCell_Sentinel_Report.docx` from `results/` and `figures/`.
The report includes the v2 method, detector comparison, validation tables, priority bands, enrichment analysis,
outstanding performers, dashboard guide, limitations and future work.

---

## Tests

```bash
pytest -q
```

The suite covers cleaning and derived metrics, graded rules, bundle scoring, stored-threshold behaviour,
review-store round trips, and a Streamlit `AppTest` smoke test including live demo scoring.

---

## Reproducibility notes

- Seed = 42; LOF/SVM/autoencoder/K-Means use it where applicable.
- Random Forest and HistGradientBoosting use identical 5-fold out-of-fold splits.
- The review DB is keyed by a dataset fingerprint + source row, so pipeline reruns keep decisions.
- The bundle records version, timestamp, detector names, thresholds, PCE metrics and training config.
- Python 3.9+; tested with pandas 2.2, scikit-learn 1.5, Streamlit 1.41, plotly 7.1.

## Known limitations

- No ground-truth fault labels; validation is indirect and rule-biased.
- The 2 % budget is a policy choice, not a measured anomaly rate.
- Random-split PCE validation can leak records from the same paper; expected PCE is optimistic for common recipes.
- Autoencoder is a shallow scikit-learn MLP; no VAE.
- Dataset has no tandem/single-junction flag, so the 33.7 % limit is imperfect for tandems.
- Missing metadata (thickness, additives) weakens the PCE baseline and the “Outstanding performer” label.
