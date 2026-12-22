"""Run the complete SolarCell Sentinel pipeline.

Examples
--------
python run_pipeline.py                         # full run, ~2-3 min
python run_pipeline.py --contamination 0.01    # tighter review budget
python run_pipeline.py --no-heavy --no-figures # fast smoke test
python run_pipeline.py --sample 5000           # quick demo on a subset
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from sentinel import detect, evaluate, preprocess, scoring
from sentinel.config import (
    DEFAULT_CONFIG,
    DETECTOR_LABELS,
    FIGURES_DIR,
    MODELS_DIR,
    PRIORITY_COLORS,
    RESULTS_DIR,
    TYPE_COLORS,
    PipelineConfig,
)

ROOT = Path(__file__).parent
C_NORM, C_ANOM, C_ACC = "#94A3B8", "#D1495B", "#2A6F97"
C_CONSENSUS = "#7C5CBF"


def _jsonable(obj):
    """Recursively convert numpy / pandas objects for json.dumps."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Series):
        return _jsonable(obj.to_dict())
    if isinstance(obj, pd.DataFrame):
        return _jsonable(obj.to_dict(orient="records"))
    return obj


def savefig(fig_dir: Path, name: str):
    plt.tight_layout()
    plt.savefig(fig_dir / name, bbox_inches="tight")
    plt.close()


def _plot_missing(raw, fig_dir):
    miss = raw.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0] * 100
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    miss.iloc[::-1].plot.barh(ax=ax, color=C_ACC)
    ax.set_xlabel("% missing")
    ax.set_title("Missing values by column (raw data)")
    savefig(fig_dir, "01_missing_values.png")


def _plot_before_after(raw, df, fig_dir):
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 5.8))
    specs = [
        ("JV_default_Voc", "Voc", "Voc (V)", (0, 1.8)),
        ("JV_default_Jsc", "Jsc", "Jsc (mA/cm²)", (0, 40)),
        ("JV_default_FF", "FF", "Fill factor", (0, 1.1)),
        ("JV_default_PCE", "PCE", "PCE (%)", (0, 36)),
    ]
    for j, (rawc, cl, lab, rng) in enumerate(specs):
        axes[0, j].hist(raw[rawc].dropna(), bins=60, color=C_NORM)
        axes[0, j].set_title(f"RAW {lab}")
        axes[0, j].set_yscale("log")
        axes[1, j].hist(df.loc[df.scorable, cl].clip(*rng), bins=60, color=C_ACC)
        axes[1, j].set_title(f"CLEAN {lab}")
    fig.suptitle("Electrical metrics before and after cleaning (clipped for display)", y=1.02)
    savefig(fig_dir, "02_before_after_cleaning.png")


def _plot_score_distribution(sc, contamination, fig_dir):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(sc["anomaly_score"], bins=60, color=C_NORM, alpha=0.75, label="Isolation Forest")
    ax.hist(sc["consensus_score"], bins=60, color=C_CONSENSUS, alpha=0.45, label="5-detector consensus")
    ax.axvline(100 * (1 - contamination), color=C_ANOM, ls="--", label=f"top {contamination:.0%} budget")
    ax.set_xlabel("Anomaly score (percentile, 100 = most anomalous)")
    ax.set_ylabel("records")
    ax.legend()
    ax.set_title("Score distributions: primary model vs consensus")
    savefig(fig_dir, "03_score_distribution.png")


def _plot_flagged_scatter(sc, fig_dir):
    fl = sc["flag_consensus"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    specs = [
        ("Voc", "Jsc", "Voc (V)", "Jsc (mA/cm²)", ((0, 1.8), (0, 35))),
        ("FF", "PCE", "Fill factor", "PCE (%)", ((0, 1.05), (0, 34))),
        ("Jsc", "PCE", "Jsc (mA/cm²)", "PCE (%)", ((0, 35), (0, 34))),
    ]
    for ax, (x, y, xl, yl, lim) in zip(axes, specs):
        ax.scatter(sc.loc[~fl, x], sc.loc[~fl, y], s=3, c=C_NORM, alpha=0.35, label="not flagged")
        ax.scatter(sc.loc[fl, x], sc.loc[fl, y], s=9, c=C_ANOM, alpha=0.85, label="flagged")
        ax.set_xlim(*lim[0])
        ax.set_ylim(*lim[1])
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
    axes[0].legend(markerscale=3)
    fig.suptitle("Consensus flags in electrical space (axes clipped to plausible range)")
    savefig(fig_dir, "04_flagged_scatter.png")


def _plot_types(sc, fig_dir):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    tc = sc["anomaly_type"].value_counts().drop("Normal", errors="ignore")
    ax.barh(tc.index[::-1], tc.values[::-1], color=[TYPE_COLORS.get(t, C_NORM) for t in tc.index[::-1]])
    for i, v in enumerate(tc.values[::-1]):
        ax.text(v, i, f" {v}", va="center")
    ax.set_title("What kind of anomalies were flagged?")
    ax.set_xlabel("records")
    savefig(fig_dir, "05_anomaly_types.png")


def _plot_agreement(ov, fig_dir):
    names = [DETECTOR_LABELS.get(c.replace("flag_", ""), c) for c in ov.columns]
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    im = ax.imshow(ov.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            v = ov.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.55 else "black", fontsize=9)
    ax.set_title("Agreement between detectors (Jaccard)")
    plt.colorbar(im, fraction=0.046)
    savefig(fig_dir, "06_model_agreement.png")


def _plot_boxplots(sc, fig_dir):
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.0))
    order = ["Normal", "Suspect measurement", "Outstanding performer", "Low / non-functional", "Unusual combination"]
    limits = {"Voc": (0, 1.8), "Jsc": (0, 35), "FF": (0, 1.05), "PCE": (0, 34)}
    for ax, m in zip(axes, ["Voc", "Jsc", "FF", "PCE"]):
        data = [sc.loc[sc.anomaly_type == t, m].clip(*limits[m]) for t in order]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, tick_labels=["Normal", "Suspect", "Outst.", "Low", "Unusual"])
        for patch, t in zip(bp["boxes"], order):
            patch.set_facecolor(TYPE_COLORS.get(t, C_NORM))
        ax.set_title(m)
        ax.tick_params(axis="x", rotation=40)
    savefig(fig_dir, "07_boxplots_by_type.png")


def _plot_enrichment(enr, fig_dir):
    if not len(enr):
        return
    e = enr.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    labels = [f"{c.replace('Perovskite_', '').replace('_stack_sequence', '')}: {str(k)[:30]}" for c, k in zip(e["column"], e["category"])]
    ax.barh(labels, e["lift"], color=C_ACC)
    ax.axvline(1, color="k", lw=0.8)
    ax.set_xlabel("lift (flag rate / overall flag rate)")
    ax.set_title("Categories over-represented among consensus flags")
    savefig(fig_dir, "08_enrichment.png")


def _plot_residuals(sc, info, fig_dir):
    ok = sc["pce_expected"].notna() & (sc["PCE"] > 0) & (sc["PCE"] <= 30)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    axes[0].scatter(sc.loc[ok, "pce_expected"], sc.loc[ok, "PCE"], s=3, alpha=0.25, c=C_ACC)
    axes[0].plot([0, 26], [0, 26], "k--", lw=1)
    axes[0].set_xlabel("Expected PCE from materials/process (out-of-fold)")
    axes[0].set_ylabel("Reported PCE")
    m = info.get("pce_metrics", {})
    axes[0].set_title(f"{info.get('pce_model', 'PCE model')}  R²={m.get('r2_oof', float('nan')):.2f}, MAE={m.get('mae_oof', float('nan')):.2f} pp")
    f2 = sc["flag_pce_residual"]
    axes[1].scatter(sc.loc[~f2, "pce_expected"], sc.loc[~f2, "pce_residual"], s=3, alpha=0.25, c=C_NORM)
    axes[1].scatter(sc.loc[f2, "pce_expected"], sc.loc[f2, "pce_residual"], s=8, c=C_ANOM)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xlabel("Expected PCE")
    axes[1].set_ylabel("Residual (reported - expected)")
    axes[1].set_title("Records performing unexpectedly (|robust z| > 3.5)")
    savefig(fig_dir, "09_rf_residuals.png")


def _plot_importance(info, fig_dir):
    imp = pd.Series(info.get("pce_importance") or {}).head(15)
    if not len(imp):
        return
    imp = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    imp.plot.barh(ax=ax, color=C_ACC)
    ax.set_title(f"What drives PCE? ({info.get('pce_model', 'model')} importance)")
    savefig(fig_dir, "10_rf_importance.png")


def _plot_kmeans(sc, info, fig_dir):
    Xs = detect.electrical_matrix(sc)[1]
    Z = PCA(2, random_state=42).fit_transform(Xs)
    fl = sc["flag_consensus"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].scatter(Z[:, 0], Z[:, 1], c=sc["kmeans_cluster"], s=3, cmap="tab10", alpha=0.5)
    axes[0].set_title(f"K-Means clusters (k={info.get('kmeans_best_k')}) in PCA space")
    axes[1].scatter(Z[~fl, 0], Z[~fl, 1], s=3, c=C_NORM, alpha=0.3)
    axes[1].scatter(Z[fl, 0], Z[fl, 1], s=8, c=C_ANOM)
    axes[1].set_title("Same space: consensus flags")
    for a in axes:
        a.set_xlabel("PC1")
        a.set_ylabel("PC2")
    savefig(fig_dir, "11_kmeans_pca.png")


def _plot_priority(sc, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    axes[0].hist(sc["review_priority"].dropna(), bins=50, color=C_CONSENSUS, alpha=0.8)
    for band, color in PRIORITY_COLORS.items():
        axes[0].axvline({"Critical": 75, "High": 55, "Medium": 35, "Low": 0}[band], color=color, ls="--", lw=1)
    axes[0].set_xlabel("review priority (0-100)")
    axes[0].set_ylabel("records")
    axes[0].set_title("Triage score distribution")
    bands = sc["priority_band"].value_counts().reindex(["Critical", "High", "Medium", "Low"]).fillna(0)
    axes[1].bar(bands.index, bands.values, color=[PRIORITY_COLORS[b] for b in bands.index])
    for i, v in enumerate(bands.values):
        axes[1].text(i, v, f"{int(v):,}", ha="center", va="bottom", fontsize=9)
    axes[1].set_title("Records by priority band")
    savefig(fig_dir, "12_review_priority.png")


def _plot_budget_curve(curves, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for name, curve in curves.items():
        axes[0].plot(curve["contamination"] * 100, curve["precision_rule"], marker="o", label=name)
        axes[1].plot(curve["contamination"] * 100, curve["mean_PCE"], marker="o", label=name)
    axes[0].set_xlabel("review budget (% of scored records)")
    axes[0].set_ylabel("share of flags that violate a rule")
    axes[0].set_title("Rule purity vs review budget")
    axes[1].set_xlabel("review budget (% of scored records)")
    axes[1].set_ylabel("mean PCE of flagged records (%)")
    axes[1].set_title("Performance of flagged records vs budget")
    for a in axes:
        a.legend(fontsize=8)
    savefig(fig_dir, "13_budget_curve.png")


def _plot_score_corr(corr, fig_dir):
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > 0.55 else "black")
    ax.set_title("Spearman correlation between scores")
    plt.colorbar(im, fraction=0.046)
    savefig(fig_dir, "14_score_correlation.png")


def build_results_table(res, rules):
    keep = [
        "source_row", "anomaly_type", "anomaly_score", "consensus_score", "review_priority", "priority_band",
        "flag_iforest", "flag_consensus", "n_models_flagging", "model_agreement", "why_flagged", "top_drivers",
        "rare_attributes", "n_rare_attributes", "flag_process_unusual", "process_score",
        "flag_lof", "flag_ocsvm", "flag_ae", "flag_elliptic",
        "Voc", "Jsc", "FF", "PCE", "PCE_calc", "consistency_ratio", "log_consistency", "consistency_abs",
        "metric_derived", "pce_expected", "pce_residual", "pce_residual_z", "flag_pce_residual", "flag_rf_residual",
        "kmeans_cluster", "kmeans_dist", "rule_severity",
    ]
    keep += list(rules.columns)
    keep += [
        "Cell_architecture", "composition_family", "Substrate_stack_sequence", "ETL_stack_sequence",
        "ETL_deposition_procedure", "Perovskite_composition_short_form", "Perovskite_additives_compounds",
        "thickness_nm", "Perovskite_deposition_procedure", "Perovskite_deposition_solvents", "anneal_temp_C",
        "anneal_time_min", "quenching", "HTL_stack_sequence", "Backcontact_stack_sequence", "encapsulated",
        "n_layers", "n_dep_steps", "process_complexity", "has_htl", "has_etl", "Cell_stack_sequence",
        "scorable", "why_not_scorable",
    ]
    keep = list(dict.fromkeys([c for c in keep if c in res.columns]))
    out = res[keep].copy()
    for c in out.select_dtypes("float").columns:
        out[c] = out[c].round(4)
    return out


def main(cfg: PipelineConfig, data_path: Path, out_dir: Path, fig_dir: Path):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    summary = {"version": cfg.version, "config": cfg.to_dict()}
    raw = preprocess.load_raw(data_path)
    if cfg.sample and cfg.sample < len(raw):
        raw = raw.sample(n=cfg.sample, random_state=cfg.seed).reset_index(drop=True)
        summary["sampled_rows"] = int(len(raw))

    summary["inspection"] = preprocess.inspect(raw)
    quality = preprocess.quality_report(raw)
    quality.to_csv(out_dir / "data_quality.csv", index=False)
    if cfg.make_figures:
        _plot_missing(raw, fig_dir)

    df, audit = preprocess.clean(raw)
    rules = preprocess.rule_flags(df)
    summary["cleaning_audit"] = audit
    summary["rule_flag_counts"] = {k: int(v) for k, v in rules[df["scorable"]].sum().items()}
    if cfg.make_figures:
        _plot_before_after(raw, df, fig_dir)

    res, info, artifacts = detect.run_all(
        df,
        rules,
        contamination=cfg.contamination,
        heavy=cfg.heavy,
        seed=cfg.seed,
        n_estimators=cfg.n_estimators,
    )
    bundle = scoring.make_bundle(artifacts, cfg.to_dict(), info)
    bundle_path = scoring.save_bundle(bundle, MODELS_DIR / "sentinel_bundle.joblib")
    summary["bundle_path"] = str(bundle_path.relative_to(ROOT))
    summary["bundle"] = bundle.summary()

    sc = res[res["scorable"]].copy()
    n_sc = len(sc)
    summary["detection"] = info
    summary["n_scored"] = int(n_sc)
    summary["flag_rate_overall"] = float(sc["flag_consensus"].mean())

    # ---------------- validation without labels ------------------------------------------------
    score_cols = {
        "Isolation Forest": "anomaly_score",
        "LOF": "lof_score",
        "One-Class SVM": "ocsvm_score",
        "Autoencoder": "ae_score",
        "Robust covariance": "elliptic_score",
        "Consensus (5)": "consensus_score",
    }
    score_cols = {k: v for k, v in score_cols.items() if v in sc.columns}
    metrics_any = evaluate.detector_metrics(sc, score_cols, "rule_any", cfg.contamination)
    metrics_hard = evaluate.detector_metrics(sc, score_cols, "rule_hard_any", cfg.contamination)
    metrics = pd.concat([metrics_any, metrics_hard], ignore_index=True)
    metrics.to_csv(out_dir / "detector_metrics.csv", index=False)
    summary["detector_metrics"] = metrics.to_dict(orient="records")

    flag_cols = [f"flag_{n}" for n in info.get("detectors", []) if f"flag_{n}" in sc.columns]
    ov = evaluate.jaccard_matrix(sc[flag_cols]) if flag_cols else pd.DataFrame()
    ov.to_csv(out_dir / "model_overlap_jaccard.csv")
    summary["model_flag_counts"] = {c: int(sc[c].sum()) for c in flag_cols}
    summary["model_overlap_jaccard"] = {c: {k: round(float(v), 3) for k, v in ov.loc[c].items()} for c in ov.index}
    summary["flagged_by_>=2_models"] = int((sc["n_models_flagging"] >= 2).sum())
    summary["flagged_by_all_models"] = int((sc["n_models_flagging"] == len(flag_cols)).sum())
    summary["flagged_by_all_4_models"] = summary["flagged_by_all_models"]  # legacy report key
    summary["n_models_available"] = len(flag_cols)

    # rule agreement, for both the old primary and the new consensus flag
    hard_rules = sc[["rule_pce_above_sq_limit", "rule_voc_implausible", "rule_jsc_implausible", "rule_ff_out_of_range"]].any(axis=1)
    summary["iforest_vs_rules"] = _rule_agreement(sc, sc["flag_iforest"], hard_rules)
    summary["consensus_vs_rules"] = _rule_agreement(sc, sc["flag_consensus"], hard_rules)

    X = sc[["Voc", "Jsc", "FF", "PCE", "log_consistency"]].to_numpy(float)
    summary["iforest_seed_stability_jaccard"] = evaluate.seed_stability(X, cfg.contamination, seeds=(1, 7, 21, 99))
    summary["consistency_ablation"] = evaluate.consistency_ablation(sc, cfg.contamination, cfg.seed)

    curves = {}
    curve_frames = []
    for name, col in [("Isolation Forest", "anomaly_score"), ("Consensus (5)", "consensus_score")]:
        if col in sc.columns:
            cv = evaluate.contamination_curve(sc, sc[col], "rule_any")
            cv["model"] = name
            curve_frames.append(cv)
            curves[name] = cv
    if curve_frames:
        pd.concat(curve_frames, ignore_index=True).to_csv(out_dir / "contamination_curve.csv", index=False)

    # sensitivity table in the old format (kept for the report script)
    client_curve = curves.get("Isolation Forest")
    if client_curve is not None:
        summary["contamination_sensitivity"] = {
            str(r.contamination): {
                "n_flagged": int(r.n_flagged),
                "mean_PCE_flagged": float(r.mean_PCE),
                "share_rule_violations": float(r.precision_rule),
            }
            for r in client_curve.itertuples()
        }

    corr = evaluate.score_correlations(sc, list(score_cols.values()) + ["review_priority"])
    corr.to_csv(out_dir / "score_correlations.csv")
    if cfg.make_figures:
        _plot_score_corr(corr, fig_dir)

    # ---------------- descriptive results -------------------------------------------------------
    summary["anomaly_type_counts"] = sc["anomaly_type"].value_counts().to_dict()
    summary["priority_band_counts"] = sc["priority_band"].value_counts().to_dict()
    metrics_cols = ["Voc", "Jsc", "FF", "PCE", "PCE_calc", "thickness_nm", "anneal_temp_C", "n_dep_steps", "n_layers"]
    metrics_cols = [c for c in metrics_cols if c in sc.columns]
    cmp_ = sc.groupby("flag_consensus")[metrics_cols].agg(["mean", "median"]).T
    cmp_.columns = ["unflagged", "flagged"]
    cmp_.to_csv(out_dir / "flagged_vs_unflagged.csv")
    by_type = sc.groupby("anomaly_type")[["Voc", "Jsc", "FF", "PCE"]].median().round(3)
    by_type["n"] = sc["anomaly_type"].value_counts()
    by_type.to_csv(out_dir / "anomaly_type_profile.csv")

    cat_cols = [
        "Cell_architecture", "composition_family", "Perovskite_composition_short_form",
        "Perovskite_deposition_procedure", "Perovskite_deposition_solvents", "ETL_stack_sequence",
        "HTL_stack_sequence", "Backcontact_stack_sequence", "Substrate_stack_sequence",
        "Perovskite_additives_compounds",
    ]
    enr = detect.enrichment(sc, "flag_consensus", cat_cols)
    enr.to_csv(out_dir / "enrichment_flagged_iforest.csv", index=False)
    enr_proc = detect.enrichment(sc, "flag_process_unusual", cat_cols)
    enr_proc.to_csv(out_dir / "enrichment_process_unusual.csv", index=False)
    arch = sc.groupby("Cell_architecture")["flag_consensus"].agg(["mean", "count"]).query("count>=30")
    summary["flag_rate_by_architecture"] = arch["mean"].round(4).to_dict()
    summary["kmeans_flag_share_by_cluster"] = (
        sc.groupby("kmeans_cluster")["flag_consensus"].agg(["mean", "count"]).round(4).to_dict("index")
        if "kmeans_cluster" in sc.columns
        else {}
    )
    summary["rf_residual_flags"] = (
        {
            "n": int(sc["flag_pce_residual"].sum()),
            "overperform": int((sc["flag_pce_residual"] & (sc["pce_residual"] > 0)).sum()),
            "underperform": int((sc["flag_pce_residual"] & (sc["pce_residual"] < 0)).sum()),
            "also_iforest": int((sc["flag_pce_residual"] & sc["flag_consensus"]).sum()),
        }
        if "flag_pce_residual" in sc.columns
        else {"n": 0, "overperform": 0, "underperform": 0, "also_iforest": 0}
    )
    summary["process_unusual"] = {
        "n": int(sc["flag_process_unusual"].sum()),
        "mean_PCE_process_unusual": float(sc.loc[sc.flag_process_unusual, "PCE"].mean()),
        "mean_PCE_other": float(sc.loc[~sc.flag_process_unusual, "PCE"].mean()),
    }
    summary["rule_profile"] = evaluate.rule_profile(sc).to_dict()

    # ---------------- figures --------------------------------------------------------------------
    if cfg.make_figures:
        _plot_score_distribution(sc, cfg.contamination, fig_dir)
        _plot_flagged_scatter(sc, fig_dir)
        _plot_types(sc, fig_dir)
        if len(ov):
            _plot_agreement(ov, fig_dir)
        _plot_boxplots(sc, fig_dir)
        _plot_enrichment(enr, fig_dir)
        if "pce_expected" in sc.columns and sc["pce_expected"].notna().any():
            _plot_residuals(sc, info, fig_dir)
            _plot_importance(info, fig_dir)
        if "kmeans_cluster" in sc.columns:
            _plot_kmeans(sc, info, fig_dir)
        _plot_priority(sc, fig_dir)
        if curves:
            _plot_budget_curve(curves, fig_dir)

    # ---------------- save results ---------------------------------------------------------------
    out = build_results_table(res, rules)
    out.to_csv(out_dir / "anomaly_results.csv", index=False)
    flagged = out[out["flag_consensus"]].sort_values(["review_priority", "anomaly_score"], ascending=False)
    flagged.to_csv(out_dir / "flagged_records_report.csv", index=False)
    queue = out[out["scorable"]].sort_values("review_priority", ascending=False).head(250)
    queue.to_csv(out_dir / "review_queue.csv", index=False)
    if "pce_residual" in out.columns:
        out[out["anomaly_type"] == "Outstanding performer"].sort_values("pce_residual", ascending=False).to_csv(
            out_dir / "outstanding_performers.csv", index=False
        )

    summary["runtime_seconds"] = round(time.time() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))

    print("\nSolarCell Sentinel v2 - run complete")
    print("=" * 62)
    print(f"rows: {len(raw):,}  scorable: {n_sc:,}  scored: {len(sc):,}")
    print(f"consensus flags: {int(sc['flag_consensus'].sum()):,} ({sc['flag_consensus'].mean():.2%})")
    print(f"anomaly types: {summary['anomaly_type_counts']}")
    print(f"priority bands: {summary['priority_band_counts']}")
    print(f"rule violations found: {int(sc['rule_any'].sum()):,}; "
          f"of consensus flags: {summary['consensus_vs_rules']['share_of_flags_that_are_rule_violations']:.1%}")
    if info.get("pce_metrics"):
        m = info["pce_metrics"]
        print(f"PCE baseline ({info['pce_model']}): R2={m['r2_oof']:.3f}, MAE={m['mae_oof']:.2f}")
    print(f"bundle: {bundle_path}")
    print(f"results: {out_dir}")
    print(f"runtime: {summary['runtime_seconds']}s")


def _rule_agreement(sc, flag, hard_rules):
    rule = sc["rule_any"]
    return {
        "rule_flagged": int(rule.sum()),
        "rule_flagged_also_model": int((rule & flag).sum()),
        "share_of_flags_that_are_rule_violations": float((rule & flag).sum() / max(int(flag.sum()), 1)),
        "recall_on_rule_violations": float((rule & flag).sum() / max(int(rule.sum()), 1)),
        "recall_on_hard_physical_violations": float((hard_rules & flag).sum() / max(int(hard_rules.sum()), 1)),
    }


def parse_args():
    ap = argparse.ArgumentParser(description="SolarCell Sentinel anomaly-detection pipeline")
    ap.add_argument("--contamination", type=float, default=DEFAULT_CONFIG.contamination,
                    help="review budget / expected share of anomalies (default 0.02)")
    ap.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seed)
    ap.add_argument("--sample", type=int, default=None, help="train on a random subset (quick demos/tests)")
    ap.add_argument("--no-heavy", action="store_true", help="Isolation Forest only (fast smoke test)")
    ap.add_argument("--no-figures", action="store_true", help="skip matplotlib figures")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "Solar_Cell_data_set2.csv")
    ap.add_argument("--output", type=Path, default=RESULTS_DIR)
    ap.add_argument("--figures", type=Path, default=FIGURES_DIR)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = PipelineConfig(
        contamination=args.contamination,
        seed=args.seed,
        heavy=not args.no_heavy,
        make_figures=not args.no_figures,
        sample=args.sample,
        output_dir=str(args.output),
    )
    main(cfg, args.data, args.output, args.figures)
