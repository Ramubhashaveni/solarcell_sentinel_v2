"""Validation helpers that work without ground-truth labels.

Physics rules are a *weak* reference, not truth. We report them separately and
also run a consistency ablation so the reader can see how much of the model's
performance depends on the engineered consistency feature.
"""
from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .detect import isolation_forest
from .features import electrical_matrix


def _safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def detector_metrics(
    df: pd.DataFrame,
    score_cols: Dict[str, str],
    label: str = "rule_any",
    contamination: float = 0.02,
) -> pd.DataFrame:
    """AP / ROC-AUC / precision@budget for each score against a weak label."""
    y = df[label].astype(int).to_numpy()
    n_pos = int(y.sum())
    budget = max(int(round(len(df) * contamination)), 1)
    rows = []
    for name, col in score_cols.items():
        if col not in df.columns:
            continue
        score = pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy(float)
        order = np.argsort(-score)
        top = order[:budget]
        tp = int(y[top].sum())
        rows.append(
            dict(
                detector=name,
                label=label,
                n_positive=n_pos,
                average_precision=float(average_precision_score(y, score)) if n_pos else np.nan,
                roc_auc=_safe_auc(y, score),
                precision_at_budget=tp / budget,
                recall_at_budget=tp / max(n_pos, 1),
                lift_at_budget=(tp / budget) / max(n_pos / len(df), 1e-9),
                budget=budget,
            )
        )
    return pd.DataFrame(rows)


def jaccard_matrix(flags: pd.DataFrame, names: Iterable[str] | None = None) -> pd.DataFrame:
    cols = [c for c in (names or flags.columns) if c in flags.columns]
    out = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for a in cols:
        for b in cols:
            union = float((flags[a] | flags[b]).sum())
            out.loc[a, b] = float((flags[a] & flags[b]).sum() / union) if union else 0.0
    return out


def contamination_curve(
    df: pd.DataFrame,
    score: pd.Series,
    label: str = "rule_any",
    grid: Iterable[float] = (0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10),
) -> pd.DataFrame:
    """Review-budget curve: how pure is the flagged set as the budget changes?"""
    y = df[label].astype(int)
    s = pd.to_numeric(score, errors="coerce").fillna(0)
    rows = []
    for c in grid:
        k = max(int(round(len(df) * c)), 1)
        top = s.nlargest(k).index
        tp = int(y.loc[top].sum())
        rows.append(
            dict(
                contamination=float(c),
                n_flagged=k,
                precision_rule=tp / k,
                recall_rule=tp / max(int(y.sum()), 1),
                mean_PCE=float(df.loc[top, "PCE"].mean()),
                share_low_pce=float((df.loc[top, "PCE"] < 1).mean()),
            )
        )
    return pd.DataFrame(rows)


def seed_stability(X: np.ndarray, contamination: float, seeds: Iterable[int] = (1, 7, 21, 99)) -> dict:
    """Refit Isolation Forest with different seeds and measure overlap with the baseline."""
    base = None
    vals = []
    for s in seeds:
        _, flag, _, _ = isolation_forest(X, contamination, seed=s)
        if base is None:
            base = flag
            continue
        union = float((flag | base).sum())
        vals.append(float((flag & base).sum() / union) if union else 1.0)
    return {"mean": float(np.mean(vals)) if vals else 1.0, "min": float(np.min(vals)) if vals else 1.0, "n_seeds": len(vals) + 1}


def consistency_ablation(sc: pd.DataFrame, contamination: float = 0.02, seed: int = 42) -> dict:
    """Compare full features with a physics-blind model (no consistency term).

    If the full model only works because it sees the engineered consistency
    feature, the two rows will differ dramatically on the consistency rule.
    """
    y = sc["rule_inconsistent_pce"].astype(int).to_numpy()
    results = {}
    for name, cols in {
        "full (5 features)": ["Voc", "Jsc", "FF", "PCE", "log_consistency"],
        "physics-blind (4 features)": ["Voc", "Jsc", "FF", "PCE"],
    }.items():
        X = sc[cols].to_numpy(float)
        raw, flag, _, _ = isolation_forest(X, contamination, seed)
        budget = max(int(round(len(sc) * contamination)), 1)
        top = np.argsort(-raw)[:budget]
        results[name] = dict(
            average_precision=float(average_precision_score(y, raw)) if y.sum() else np.nan,
            roc_auc=_safe_auc(y, raw),
            precision_at_budget=float(y[top].sum() / budget),
            recall_at_budget=float(y[top].sum() / max(y.sum(), 1)),
        )
    return results


def score_correlations(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    cols = [c for c in cols if c in df.columns]
    return df[cols].corr(method="spearman").round(3)


def rule_profile(sc: pd.DataFrame) -> pd.DataFrame:
    """How many flagged records fire each rule, split by anomaly type."""
    rules = [c for c in sc.columns if c.startswith("rule_") and c not in ("rule_any", "rule_hard_any", "rule_severity")]
    if not rules:
        return pd.DataFrame()
    out = sc.groupby("anomaly_type")[rules].sum().astype(int)
    out.loc["All scored"] = sc[rules].sum().astype(int)
    return out
