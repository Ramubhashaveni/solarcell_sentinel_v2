"""Per-record explanations: robust z-scores plus model-agnostic occlusion drivers."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

ELEC_COLS = ["Voc", "Jsc", "FF", "PCE", "log_consistency"]
NICE = {
    "Voc": "Voc",
    "Jsc": "Jsc",
    "FF": "fill factor",
    "PCE": "PCE",
    "log_consistency": "PCE vs Voc x Jsc x FF mismatch",
}


def robust_z(df: pd.DataFrame, cols: Sequence[str] = ELEC_COLS) -> pd.DataFrame:
    med = df[list(cols)].median()
    mad = (df[list(cols)] - med).abs().median().replace(0, 1e-9) * 1.4826
    return (df[list(cols)] - med) / mad


def explain_reasons(df: pd.DataFrame, top_n: int = 3) -> pd.Series:
    """Human-readable reasons built from robust z-scores (median/MAD)."""
    cols = [c for c in ELEC_COLS if c in df.columns]
    z = robust_z(df, cols)
    absz = z.abs().to_numpy()
    order = np.argsort(-absz, axis=1)[:, :top_n]
    text: List[str] = []
    for i in range(len(df)):
        bits = []
        for j in order[i]:
            zz = float(z.iloc[i, j])
            if abs(zz) < 2.5:
                continue
            c = cols[j]
            zt = f"z={zz:+.1f}" if abs(zz) < 99 else ("z>+99" if zz > 0 else "z<-99")
            if c == "log_consistency":
                bits.append(f"{NICE[c]} ({zt})")
            else:
                bits.append(f"{NICE[c]} {'very ' if abs(zz) > 5 else ''}{'high' if zz > 0 else 'low'} ({zt})")
        text.append("; ".join(bits) if bits else "no single metric extreme (unusual combination)")
    return pd.Series(text, index=df.index)


def occlusion_drivers(
    X: np.ndarray,
    base_raw: np.ndarray,
    model,
    feature_names: Sequence[str],
    mask: np.ndarray,
    medians: Dict[str, float],
    top_n: int = 3,
    min_delta: float = 1e-4,
    index: pd.Index | None = None,
) -> pd.Series:
    """Which features push a flagged record towards 'anomalous'?

    For each feature we replace its value with the training median and measure
    how much the Isolation Forest score drops. This is model-agnostic and cheap
    when restricted to the flagged rows that a human will actually review.
    """
    out = pd.Series("", index=index if index is not None else np.arange(len(base_raw)), dtype=object)
    idx = np.where(mask)[0]
    if idx.size == 0:
        return out

    base = base_raw[idx]
    deltas = np.zeros((idx.size, len(feature_names)), dtype=float)
    for j, name in enumerate(feature_names):
        modified = X[idx].copy()
        modified[:, j] = medians.get(name, 0.0)
        raw_mod = -model.score_samples(modified)
        deltas[:, j] = base - raw_mod  # positive => removing this feature lowers anomaly score

    for k, row_i in enumerate(idx):
        order = np.argsort(-deltas[k])[:top_n]
        bits = []
        for j in order:
            d = deltas[k, j]
            if d <= min_delta:
                continue
            bits.append(f"{NICE.get(feature_names[j], feature_names[j])} (+{d:.2f})")
        out.iloc[row_i] = "; ".join(bits)
    return out
