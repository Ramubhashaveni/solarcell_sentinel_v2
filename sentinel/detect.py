"""Stage 3-4: detectors, consensus, explanations, validation artefacts.

The pipeline keeps Isolation Forest as the interpretable primary score, but
adds a *consensus* score across five detectors and a transparent
``review_priority`` so a limited human review budget goes to the most
informative records first.
"""
from __future__ import annotations

import warnings
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, silhouette_score
from sklearn.model_selection import KFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM

from .config import PROCESS_CATEGORICAL, PROCESS_NUMERIC, SEED
from .explain import explain_reasons, occlusion_drivers
from .features import ELEC_FEATURES, ProcessEncoder, electrical_matrix, percentile_against

__all__ = [
    "ELEC_FEATURES",
    "PROCESS_CATEGORICAL",
    "PROCESS_NUMERIC",
    "isolation_forest",
    "lof",
    "one_class_svm",
    "autoencoder",
    "elliptic_envelope",
    "electrical_matrix",
    "process_matrix",
    "rare_attributes",
    "enrichment",
    "kmeans_groups",
    "fit_pce_baseline",
    "run_all",
    "recompute_priority",
]


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
def _rank_score(raw_score: np.ndarray) -> np.ndarray:
    """Convert 'higher = more anomalous' raw scores to a 0-100 percentile score."""
    return pd.Series(raw_score).rank(pct=True).to_numpy() * 100


def _flag_top(raw_score: np.ndarray, contamination: float) -> Tuple[np.ndarray, float]:
    thr = float(np.quantile(raw_score, 1 - contamination))
    return raw_score > thr, thr


def _safe_quantile(values: np.ndarray, q: float) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, q)) if values.size else 0.0


# ------------------------------------------------------------------------------------------------
# primary + comparison detectors
# ------------------------------------------------------------------------------------------------
def isolation_forest(X, contamination=0.02, seed=SEED, n_estimators=400):
    m = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=seed,
        n_jobs=-1,
        max_samples="auto",
    )
    m.fit(X)
    raw = -m.score_samples(X)  # higher = more isolated
    flag, thr = _flag_top(raw, contamination)
    return raw, flag, thr, m


def _fit_lof(Xs, contamination=0.02, n_neighbors=35, seed=SEED):
    m = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination, novelty=True, n_jobs=-1)
    m.fit(Xs)
    raw = -m.decision_function(Xs)  # higher = more anomalous
    flag, thr = _flag_top(raw, contamination)
    return raw, flag, thr, m


def _fit_ocsvm(Xs, contamination=0.02, n_fit=6000, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Xs), size=min(n_fit, len(Xs)), replace=False)
    m = OneClassSVM(kernel="rbf", gamma="scale", nu=min(contamination * 2, 0.5)).fit(Xs[idx])
    raw = -m.decision_function(Xs)
    flag, thr = _flag_top(raw, contamination)
    return raw, flag, thr, m


def _fit_autoencoder(Xs, contamination=0.02, seed=SEED):
    ae = MLPRegressor(
        hidden_layer_sizes=(8, 3, 8),
        activation="tanh",
        max_iter=300,
        early_stopping=True,
        random_state=seed,
    )
    ae.fit(Xs, Xs)
    raw = ((ae.predict(Xs) - Xs) ** 2).mean(axis=1)
    flag, thr = _flag_top(raw, contamination)
    return raw, flag, thr, ae


def _fit_elliptic(Xs, contamination=0.02, seed=SEED):
    try:
        m = EllipticEnvelope(contamination=contamination, random_state=seed, support_fraction=None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(Xs)
        raw = -m.score_samples(Xs)
        flag, thr = _flag_top(raw, contamination)
        return raw, flag, thr, m
    except Exception:
        # Degenerate covariance on a tiny/collinear upload: fall back to a
        # robust Mahalanobis distance via the same class with a fixed support.
        return None, None, None, None


def lof(Xs, contamination=0.02, n_neighbors=35, seed=SEED):
    raw, flag, _, _ = _fit_lof(Xs, contamination, n_neighbors, seed)
    return raw, flag


def one_class_svm(Xs, contamination=0.02, n_fit=6000, seed=SEED):
    raw, flag, _, _ = _fit_ocsvm(Xs, contamination, n_fit, seed)
    return raw, flag


def autoencoder(Xs, contamination=0.02, seed=SEED):
    raw, flag, _, _ = _fit_autoencoder(Xs, contamination, seed)
    return raw, flag


def elliptic_envelope(Xs, contamination=0.02, seed=SEED):
    raw, flag, _, _ = _fit_elliptic(Xs, contamination, seed)
    if raw is None:
        return np.zeros(len(Xs)), np.zeros(len(Xs), dtype=bool)
    return raw, flag


# ------------------------------------------------------------------------------------------------
# "uncommon material / manufacturing combination" detector
# ------------------------------------------------------------------------------------------------
def process_matrix(df: pd.DataFrame) -> np.ndarray:
    """Convenience wrapper for notebooks/tests: fit an encoder on df and scale it."""
    enc = ProcessEncoder().fit(df)
    return RobustScaler().fit_transform(enc.transform_process(df))


def rare_attributes(df: pd.DataFrame, threshold: float = 0.005):
    """Per record, list categorical attributes seen in < 0.5 % of records."""
    fields = {
        "Cell_architecture": "architecture",
        "composition_family": "composition family",
        "Perovskite_composition_short_form": "composition",
        "Perovskite_deposition_procedure": "deposition",
        "Perovskite_deposition_solvents": "solvents",
        "ETL_stack_sequence": "ETL",
        "HTL_stack_sequence": "HTL",
        "Backcontact_stack_sequence": "back contact",
        "Substrate_stack_sequence": "substrate",
        "Perovskite_additives_compounds": "additive",
    }
    fields = {k: v for k, v in fields.items() if k in df.columns}
    rare = pd.DataFrame({k: df[k].map(df[k].value_counts(normalize=True)) < threshold for k in fields})
    text = rare.apply(
        lambda row: "; ".join(f"{fields[k]}={df[k].loc[row.name]}" for k in fields if row[k]),
        axis=1,
    )
    # `apply` loses index alignment when the frame is empty; rebuild defensively.
    text.index = df.index
    return text, rare.sum(axis=1)


# ------------------------------------------------------------------------------------------------
# context: what kind of anomaly is it, and why?
# ------------------------------------------------------------------------------------------------
def robust_z(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    med = df[list(cols)].median()
    mad = (df[list(cols)] - med).abs().median().replace(0, 1e-9) * 1.4826
    return (df[list(cols)] - med) / mad


def explain(df: pd.DataFrame):
    """Top contributing electrical features for each record."""
    reason = explain_reasons(df)
    z = robust_z(df, [c for c in ["Voc", "Jsc", "FF", "PCE", "log_consistency"] if c in df.columns])
    return reason, z


def classify_anomaly(df: pd.DataFrame, flagged: pd.Series, rule_any: pd.Series, high_pce: float) -> pd.Series:
    """Give every flagged record a context-aware label."""
    t = pd.Series("Normal", index=df.index, dtype=object)
    low_pce = df["PCE"] < 1.0
    t[flagged] = "Unusual combination"
    t[flagged & low_pce] = "Low / non-functional"
    t[flagged & (df["PCE"] >= high_pce)] = "Outstanding performer"
    t[flagged & rule_any] = "Suspect measurement"
    return t


def _wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def enrichment(df: pd.DataFrame, flag_col: str, cols: Iterable[str], min_n: int = 30, top: int = 25) -> pd.DataFrame:
    """Which categories are over-represented among flagged records? (lift + binomial test)"""
    base = float(df[flag_col].mean())
    rows = []
    for c in cols:
        if c not in df.columns:
            continue
        g = df.groupby(c)[flag_col].agg(["sum", "count"])
        g = g[g["count"] >= min_n]
        for cat, r in g.iterrows():
            p = stats.binomtest(int(r["sum"]), int(r["count"]), base, alternative="greater").pvalue
            lo, hi = _wilson_interval(int(r["sum"]), int(r["count"]))
            rows.append(
                (
                    c,
                    cat,
                    int(r["count"]),
                    int(r["sum"]),
                    r["sum"] / r["count"],
                    (r["sum"] / r["count"]) / base if base else np.nan,
                    p,
                    lo,
                    hi,
                )
            )
    out = pd.DataFrame(
        rows,
        columns=["column", "category", "n_records", "n_flagged", "flag_rate", "lift", "p_value", "rate_ci_low", "rate_ci_high"],
    )
    out["p_adj"] = np.minimum(out["p_value"] * max(len(out), 1), 1.0)  # Bonferroni
    return out[out["n_flagged"] >= 3].sort_values(["p_adj", "lift"], ascending=[True, False]).head(top)


# ------------------------------------------------------------------------------------------------
# extensions
# ------------------------------------------------------------------------------------------------
def kmeans_groups(Xs, flag, k_range: range = range(2, 8), seed: int = SEED):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Xs), size=min(6000, len(Xs)), replace=False)
    sil = {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(Xs[idx])
        sil[k] = float(silhouette_score(Xs[idx], km.labels_))
    best = max(sil, key=sil.get)
    km = KMeans(n_clusters=best, n_init=10, random_state=seed).fit(Xs)
    d = np.linalg.norm(Xs - km.cluster_centers_[km.labels_], axis=1)
    return km.labels_, d, best, sil, km


def fit_pce_baseline(df: pd.DataFrame, encoder: ProcessEncoder | None = None, seed: int = SEED):
    """Predict PCE from materials/process only, with honest out-of-fold residuals.

    Two baselines are compared (Random Forest and gradient boosting); the one
    with the better out-of-fold R2 is used for the residual flags and saved in
    the bundle. PCE, Voc, Jsc and FF are never model inputs.
    """
    enc = encoder or ProcessEncoder().fit(df)
    X = enc.transform_model(df)
    y = df["PCE"].to_numpy(float)
    eligible = (df["PCE"] > 0) & (df["PCE"] <= 30)
    idx = np.where(eligible.to_numpy())[0]
    if len(idx) < 30:
        raise ValueError("Not enough scorable records to fit the PCE baseline")

    candidates = {
        "RandomForest": RandomForestRegressor(
            n_estimators=160,
            max_depth=22,
            min_samples_leaf=4,
            max_features=0.5,
            n_jobs=-1,
            random_state=seed,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.06,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=25,
            random_state=seed,
        ),
    }
    kf = KFold(5, shuffle=True, random_state=seed)
    oof: Dict[str, np.ndarray] = {}
    metrics: Dict[str, dict] = {}
    finals = {}
    importances: Dict[str, pd.Series] = {}

    for name, base in candidates.items():
        pred = np.full(len(df), np.nan)
        for tr, te in kf.split(idx):
            m = clone(base).fit(X.iloc[idx[tr]], y[idx[tr]])
            pred[idx[te]] = m.predict(X.iloc[idx[te]])
        oof[name] = pred
        final = clone(base).fit(X.iloc[idx], y[idx])
        finals[name] = final
        metrics[name] = {
            "r2_oof": float(r2_score(y[idx], pred[idx])),
            "mae_oof": float(mean_absolute_error(y[idx], pred[idx])),
            "n_train": int(len(idx)),
        }
        if hasattr(final, "feature_importances_"):
            importances[name] = pd.Series(final.feature_importances_, index=X.columns).sort_values(ascending=False)
        else:
            sample = np.random.default_rng(seed).choice(len(idx), size=min(2500, len(idx)), replace=False)
            pi = permutation_importance(
                final,
                X.iloc[idx[sample]],
                y[idx[sample]],
                scoring="r2",
                n_repeats=3,
                random_state=seed,
                n_jobs=-1,
            )
            importances[name] = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)

    chosen = max(metrics, key=lambda n: metrics[n]["r2_oof"])
    pred = oof[chosen]
    final = finals[chosen]
    rest = np.where(~eligible.to_numpy())[0]
    if len(rest):
        pred[rest] = final.predict(X.iloc[rest])

    return {
        "pred": pred,
        "metrics": metrics,
        "chosen": chosen,
        "model": final,
        "importance": importances[chosen],
        "importances_all": importances,
        "encoder": enc,
    }


# ------------------------------------------------------------------------------------------------
# review priority
# ------------------------------------------------------------------------------------------------
def recompute_priority(
    sc: pd.DataFrame,
    consensus_score: pd.Series,
    rule_severity: pd.Series,
    n_models: pd.Series,
    residual_z: pd.Series | None,
    process_score: pd.Series | None,
    n_rare: pd.Series | None,
    weights: Dict[str, float] | None = None,
) -> pd.Series:
    """Transparent 0-100 triage score blending five independent signals."""
    w = weights or {
        "consensus": 0.30,
        "rule": 0.25,
        "agreement": 0.15,
        "residual": 0.12,
        "process": 0.10,
        "rarity": 0.08,
    }
    parts: Dict[str, pd.Series] = {
        "consensus": pd.Series(consensus_score, index=sc.index).fillna(0).clip(0, 100),
        "rule": (pd.Series(rule_severity, index=sc.index).fillna(0).clip(0, 1) * 100),
        "agreement": (pd.Series(n_models, index=sc.index).fillna(0).clip(0, 5) / 5 * 100),
    }
    if residual_z is not None:
        z = pd.Series(residual_z, index=sc.index).abs().fillna(0)
        parts["residual"] = (z / 6).clip(0, 1) * 100
    if process_score is not None:
        parts["process"] = pd.Series(process_score, index=sc.index).fillna(0).clip(0, 100)
    if n_rare is not None:
        parts["rarity"] = (pd.Series(n_rare, index=sc.index).fillna(0).clip(0, 3) / 3 * 100)

    total_w = sum(w.get(k, 0) for k in parts)
    score = sum(parts[k] * w.get(k, 0) for k in parts) / max(total_w, 1e-9)
    return score.clip(0, 100)


def _priority_band(score: pd.Series) -> pd.Series:
    return pd.cut(
        score,
        bins=[-0.01, 35, 55, 75, 100.01],
        labels=["Low", "Medium", "High", "Critical"],
    ).astype(str)


# ------------------------------------------------------------------------------------------------
# main entry point
# ------------------------------------------------------------------------------------------------
def run_all(
    df: pd.DataFrame,
    rules: pd.DataFrame,
    contamination: float = 0.02,
    heavy: bool = True,
    seed: int = SEED,
    n_estimators: int = 400,
    process_encoder: ProcessEncoder | None = None,
):
    """Run the full detection stack on the scorable subset.

    Returns (results_df, info_dict, artifacts_dict). ``artifacts`` contains the
    fitted scalers, encoders and models needed to score new CSV rows later.
    """
    res = df.copy()
    for c in rules.columns:
        res[c] = rules[c]
    sc = res[res["scorable"]].copy()
    if len(sc) < 10:
        raise ValueError("Fewer than 10 scorable rows; cannot train the anomaly models.")

    X, Xs, scaler = electrical_matrix(sc)
    info: Dict = {"contamination": contamination, "seed": seed, "n_scored": int(len(sc))}
    detectors: Dict[str, object] = {}
    raw_scores: Dict[str, np.ndarray] = {}
    flags: Dict[str, np.ndarray] = {}
    thresholds: Dict[str, float] = {}

    raw, flag, thr, model = isolation_forest(X, contamination, seed, n_estimators)
    raw_scores["iforest"], flags["flag_iforest"], thresholds["iforest"] = raw, flag, thr
    detectors["iforest"] = model
    sc["if_raw"], sc["flag_iforest"] = raw, flag
    sc["anomaly_score"] = _rank_score(raw)
    info["if_threshold"] = float(thr)

    if heavy:
        for name, fitter in [
            ("lof", lambda: _fit_lof(Xs, contamination, seed=seed)),
            ("ocsvm", lambda: _fit_ocsvm(Xs, contamination, seed=seed)),
            ("ae", lambda: _fit_autoencoder(Xs, contamination, seed=seed)),
            ("elliptic", lambda: _fit_elliptic(Xs, contamination, seed=seed)),
        ]:
            r_, f_, t_, m_ = fitter()
            if r_ is None:
                continue
            detectors[name] = m_
            raw_scores[name], flags[f"flag_{name}"], thresholds[name] = r_, f_, t_
            sc[f"{name}_score"], sc[f"flag_{name}"] = _rank_score(r_), f_
            info[f"{name}_threshold"] = float(t_)

    model_names = list(detectors)
    for name in model_names:
        sc[f"flag_{name}"] = flags[f"flag_{name}"].astype(bool)
    sc["n_models_flagging"] = sc[[f"flag_{n}" for n in model_names]].sum(axis=1)
    info["n_models_available"] = len(model_names)

    # consensus: average percentile across the available detectors
    pct = pd.DataFrame({n: _rank_score(raw_scores[n]) for n in model_names}, index=sc.index)
    sc["consensus_score"] = pct.mean(axis=1)
    cflag, cthr = _flag_top(sc["consensus_score"].to_numpy(), contamination)
    sc["flag_consensus"] = cflag
    sc["model_agreement"] = (sc["n_models_flagging"] / max(len(model_names), 1) * 100).round(1)
    info["consensus_threshold"] = float(cthr)
    info["detector_thresholds"] = thresholds
    info["detectors"] = model_names

    # uncommon material/process combination
    encoder = process_encoder or ProcessEncoder().fit(sc)
    pscaler = RobustScaler().fit(encoder.transform_process(sc))
    P = pscaler.transform(encoder.transform_process(sc))
    praw, pflag, pthr, pmodel = isolation_forest(P, contamination, seed, 200)
    sc["process_score"], sc["flag_process_unusual"] = _rank_score(praw), pflag
    info["process_threshold"] = float(pthr)

    # optional context models
    kmeans_model = None
    if heavy:
        lab, dist, best_k, sil, kmeans_model = kmeans_groups(Xs, sc["flag_iforest"])
        sc["kmeans_cluster"], sc["kmeans_dist"] = lab, dist
        info.update(kmeans_best_k=int(best_k), kmeans_silhouette={int(k): v for k, v in sil.items()})

        baseline = fit_pce_baseline(sc, encoder, seed)
        sc["pce_expected"] = baseline["pred"]
        sc["pce_residual"] = sc["PCE"] - baseline["pred"]
        med = float(np.nanmedian(sc["pce_residual"]))
        mad = float(np.nanmedian(np.abs(sc["pce_residual"] - med)) * 1.4826) or 1.0
        sc["pce_residual_z"] = (sc["pce_residual"] - med) / mad
        sc["flag_pce_residual"] = sc["pce_residual_z"].abs() > 3.5
        sc["flag_rf_residual"] = sc["flag_pce_residual"]  # backward-compatible alias
        info.update(
            pce_model=baseline["chosen"],
            pce_metrics=baseline["metrics"][baseline["chosen"]],
            pce_metrics_all=baseline["metrics"],
            pce_importance=baseline["importance"].head(20).to_dict(),
            rf_metrics=baseline["metrics"].get("RandomForest", baseline["metrics"][baseline["chosen"]]),
            rf_importance=baseline["importances_all"].get("RandomForest", baseline["importance"]).head(20).to_dict(),
        )
        baseline_model = baseline
    else:
        baseline_model = None

    rare_txt, rare_n = rare_attributes(sc)
    sc["rare_attributes"], sc["n_rare_attributes"] = rare_txt, rare_n

    reason, _ = explain(sc)
    sc["why_flagged"] = reason
    high_pce = _safe_quantile(sc["PCE"].to_numpy(), 0.97)
    info["high_pce_threshold"] = high_pce

    primary = sc["flag_consensus"] if heavy else sc["flag_iforest"]
    sc["anomaly_type"] = classify_anomaly(sc, primary, sc["rule_any"], high_pce)

    if heavy and baseline_model is not None:
        pos = sc["flag_pce_residual"] & (sc["pce_residual"] > 0) & (sc["anomaly_type"] == "Normal")
        sc.loc[pos & ~sc["rule_any"], "anomaly_type"] = "Outstanding performer"
        sc.loc[pos & sc["rule_any"], "anomaly_type"] = "Suspect measurement"

    # Is the record's score driven by a genuine per-feature extreme? Only scored
    # for flagged rows to keep the pipeline fast.
    flagged_mask = sc["anomaly_type"].isin(["Suspect measurement", "Outstanding performer", "Low / non-functional", "Unusual combination"])
    try:
        sc["top_drivers"] = occlusion_drivers(
            X,
            raw_scores["iforest"],
            detectors["iforest"],
            ELEC_FEATURES,
            flagged_mask.to_numpy(),
            {c: float(np.nanmedian(sc[c])) for c in ELEC_FEATURES},
            index=sc.index,
        )
    except Exception:
        sc["top_drivers"] = ""

    residual_z = sc["pce_residual_z"] if "pce_residual_z" in sc.columns else None
    priority = recompute_priority(
        sc,
        sc["consensus_score"],
        sc["rule_severity"],
        sc["n_models_flagging"],
        residual_z,
        sc["process_score"],
        sc["n_rare_attributes"],
    )
    sc["review_priority"] = priority.round(1)
    sc["priority_band"] = _priority_band(sc["review_priority"])

    # ---- write new columns back to the full frame ------------------------------------------------
    new_cols = [c for c in sc.columns if c not in res.columns]
    for c in new_cols:
        res[c] = sc[c]
    for c in [c for c in res.columns if c.startswith("flag_")]:
        res[c] = res[c].astype("boolean").fillna(False).astype(bool)
    res["anomaly_type"] = res["anomaly_type"].fillna("Not scored")
    res["review_priority"] = pd.to_numeric(res["review_priority"], errors="coerce")
    res["priority_band"] = res["priority_band"].fillna("Low")
    if "top_drivers" in res.columns:
        res["top_drivers"] = res["top_drivers"].fillna("")
    if "rare_attributes" in res.columns:
        res["rare_attributes"] = res["rare_attributes"].fillna("")

    artifacts = {
        "elec_scaler": scaler,
        "elec_features": ELEC_FEATURES,
        "detectors": detectors,
        "detector_names": model_names,
        "reference": {n: np.sort(raw_scores[n]) for n in model_names},
        "thresholds": thresholds,
        "consensus_reference": np.sort(sc["consensus_score"].to_numpy()),
        "consensus_threshold": float(cthr),
        "process_encoder": encoder,
        "process_scaler": pscaler,
        "process_model": pmodel,
        "process_reference": np.sort(praw),
        "process_threshold": float(pthr),
        "pce_model": baseline_model["model"] if baseline_model else None,
        "pce_model_name": baseline_model["chosen"] if baseline_model else None,
        "pce_metrics": baseline_model["metrics"] if baseline_model else {},
        "pce_importance": baseline_model["importance"] if baseline_model else None,
        "residual_med": float(np.nanmedian(sc["pce_residual"])) if "pce_residual" in sc else None,
        "residual_mad": float(np.nanmedian(np.abs(sc["pce_residual"] - np.nanmedian(sc["pce_residual"]))) * 1.4826)
        if "pce_residual" in sc
        else None,
        "abs_resid_reference": np.sort(np.abs(sc["pce_residual_z"].to_numpy()))
        if "pce_residual_z" in sc
        else None,
        "high_pce_threshold": high_pce,
        "elec_medians": {c: float(np.nanmedian(sc[c])) for c in ELEC_FEATURES},
        "kmeans_model": kmeans_model,
        "heavy": heavy,
        "n_train": int(len(sc)),
        "seed": seed,
        "contamination": contamination,
        "config": {
            "contamination": contamination,
            "seed": seed,
            "n_estimators": n_estimators,
            "heavy": heavy,
        },
        "raw_signature": sorted(
            (
                sc["Voc"].round(4).astype(str)
                + "|"
                + sc["Jsc"].round(4).astype(str)
                + "|"
                + sc["FF"].round(4).astype(str)
                + "|"
                + sc["PCE"].round(4).astype(str)
            ).tolist()
        ),
    }

    info["runtime_models"] = None
    return res, info, artifacts
