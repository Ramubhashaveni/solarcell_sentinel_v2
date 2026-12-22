"""Reusable feature builders.

The electrical anomaly models and the materials/process models use different
representations. Both are encapsulated here so the training pipeline and the
live-scoring bundle construct exactly the same matrices.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, RobustScaler

from .config import PROCESS_CATEGORICAL, PROCESS_NUMERIC

ELEC_FEATURES: List[str] = ["Voc", "Jsc", "FF", "PCE", "log_consistency"]
CLIP = 15.0


def electrical_matrix(df: pd.DataFrame, scaler: RobustScaler | None = None):
    """Return (raw matrix, robust-scaled-and-clipped matrix, fitted scaler)."""
    X = df[ELEC_FEATURES].to_numpy(float)
    if scaler is None:
        scaler = RobustScaler().fit(X)
    Xs = np.clip(scaler.transform(X), -CLIP, CLIP)
    return X, Xs, scaler


def percentile_against(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Percentile of new values against a stored sorted reference distribution."""
    ref = np.asarray(reference, dtype=float)
    if ref.size == 0:
        return np.zeros(len(values), dtype=float)
    ref = np.sort(ref)
    pos = np.searchsorted(ref, np.asarray(values, dtype=float), side="right")
    return np.clip(pos / ref.size * 100.0, 0.0, 100.0)


@dataclass
class ProcessEncoder:
    """Frequency-encode process descriptors for anomalies and ordinal-encode them for PCE.

    One object stores everything needed to transform unseen CSV rows, so it can
    be serialised inside the model bundle.
    """

    top_n: int = 50
    rare_threshold: float = 0.005
    frequency: Dict[str, Dict[str, float]] = field(default_factory=dict)
    kept_categories: Dict[str, List[str]] = field(default_factory=dict)
    numeric_medians: Dict[str, float] = field(default_factory=dict)
    ordinal: OrdinalEncoder | None = None
    n_train: int = 0

    def fit(self, df: pd.DataFrame) -> "ProcessEncoder":
        self.n_train = len(df)
        for c in PROCESS_CATEGORICAL:
            vc = df[c].value_counts(normalize=True)
            self.frequency[c] = vc.to_dict()
            self.kept_categories[c] = vc.head(self.top_n).index.tolist()
        self.numeric_medians = {c: float(df[c].median()) for c in PROCESS_NUMERIC if c in df.columns}

        cats = self._categorical_frame(df)
        self.ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.ordinal.fit(cats)
        return self

    def _categorical_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for c in PROCESS_CATEGORICAL:
            keep = set(self.kept_categories.get(c, []))
            out[c] = df[c].where(df[c].isin(keep), "Other")
        return out

    def transform_process(self, df: pd.DataFrame) -> np.ndarray:
        """Frequency encoding + numeric settings, robust-scaled. Used by the anomaly model."""
        parts = []
        floor = 0.5 / max(self.n_train, 1)
        for c in PROCESS_CATEGORICAL:
            freq = df[c].map(self.frequency.get(c, {})).fillna(floor).astype(float)
            parts.append(np.log10(freq).to_numpy())
            parts.append((freq < self.rare_threshold).astype(float).to_numpy())
        for c in PROCESS_NUMERIC:
            v = pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)
            parts.append(v.fillna(self.numeric_medians.get(c, 0.0)).to_numpy(float))
        return np.column_stack(parts)

    def transform_model(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ordinal-encoded categories + numeric settings. Used by the PCE baseline."""
        cats = self._categorical_frame(df)
        assert self.ordinal is not None, "ProcessEncoder must be fitted first"
        encoded = self.ordinal.transform(cats)
        out = pd.DataFrame(encoded, columns=PROCESS_CATEGORICAL, index=df.index)
        for c in PROCESS_NUMERIC:
            v = pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)
            out[c] = v.fillna(self.numeric_medians.get(c, -1.0))
        return out

    @property
    def model_columns(self) -> List[str]:
        return list(PROCESS_CATEGORICAL) + list(PROCESS_NUMERIC)
