"""Reusable model bundle: save once after training, score new CSVs without retraining."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from . import preprocess
from .config import BUNDLE_PATH, DEFAULT_CONFIG, VERSION
from .detect import (
    _priority_band,
    classify_anomaly,
    rare_attributes,
    recompute_priority,
)
from .explain import explain_reasons, occlusion_drivers
from .features import ELEC_FEATURES, ProcessEncoder, electrical_matrix, percentile_against


@dataclass
class SentinelBundle:
    """All fitted objects needed to score unseen solar-cell records."""

    version: str
    created_at: str
    config: dict
    elec_scaler: RobustScaler
    elec_medians: Dict[str, float]
    detectors: Dict[str, object]
    detector_names: List[str]
    reference: Dict[str, np.ndarray]
    thresholds: Dict[str, float]
    consensus_reference: np.ndarray
    consensus_threshold: float
    process_encoder: ProcessEncoder
    process_scaler: RobustScaler
    process_model: object
    process_reference: np.ndarray
    process_threshold: float
    pce_model: object
    pce_model_name: Optional[str]
    pce_metrics: dict
    residual_med: Optional[float]
    residual_mad: Optional[float]
    abs_resid_reference: Optional[np.ndarray]
    high_pce_threshold: float
    training: dict = field(default_factory=dict)
    notes: str = ""

    def summary(self) -> dict:
        # raw_signature is a large per-record fingerprint used only for
        # "seen in training" checks; keep it in the joblib bundle but out of
        # the human-readable summary JSON.
        training = {k: v for k, v in self.training.items() if k != "raw_signature"}
        if "raw_signature" in self.training:
            training["n_raw_signatures"] = len(self.training["raw_signature"])
        return {
            "version": self.version,
            "created_at": self.created_at,
            "detectors": self.detector_names,
            "pce_model": self.pce_model_name,
            "pce_metrics": self.pce_metrics,
            "training": training,
            "config": self.config,
            "notes": self.notes,
        }


def make_bundle(artifacts: dict, config: dict | None = None, info: dict | None = None) -> SentinelBundle:
    cfg = config or DEFAULT_CONFIG.to_dict()
    return SentinelBundle(
        version=VERSION,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        config=cfg,
        elec_scaler=artifacts["elec_scaler"],
        elec_medians=artifacts["elec_medians"],
        detectors=artifacts["detectors"],
        detector_names=artifacts["detector_names"],
        reference=artifacts["reference"],
        thresholds=artifacts["thresholds"],
        consensus_reference=artifacts["consensus_reference"],
        consensus_threshold=artifacts["consensus_threshold"],
        process_encoder=artifacts["process_encoder"],
        process_scaler=artifacts["process_scaler"],
        process_model=artifacts["process_model"],
        process_reference=artifacts["process_reference"],
        process_threshold=artifacts["process_threshold"],
        pce_model=artifacts["pce_model"],
        pce_model_name=artifacts["pce_model_name"],
        pce_metrics=artifacts["pce_metrics"],
        residual_med=artifacts["residual_med"],
        residual_mad=artifacts["residual_mad"],
        abs_resid_reference=artifacts["abs_resid_reference"],
        high_pce_threshold=artifacts["high_pce_threshold"],
        training={
            "n_train": artifacts.get("n_train"),
            "heavy": artifacts.get("heavy"),
            "seed": artifacts.get("seed"),
            "contamination": artifacts.get("contamination"),
            "raw_signature": artifacts.get("raw_signature", []),
            "info": {k: v for k, v in (info or {}).items() if isinstance(v, (int, float, str, bool, list, dict, type(None)))},
        },
    )


def save_bundle(bundle: SentinelBundle, path: str | Path = BUNDLE_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_bundle(path: str | Path = BUNDLE_PATH) -> SentinelBundle:
    return joblib.load(Path(path))


def _raw_score(name: str, model, X: np.ndarray, Xs: np.ndarray) -> np.ndarray:
    """Return a score where higher always means more anomalous."""
    if name == "iforest":
        return -model.score_samples(X)
    if name in ("lof", "ocsvm"):
        return -model.decision_function(Xs)
    if name == "elliptic":
        return -model.score_samples(Xs)
    if name == "ae":
        return ((model.predict(Xs) - Xs) ** 2).mean(axis=1)
    raise ValueError(f"Unknown detector: {name}")


def score_new(raw_df: pd.DataFrame, bundle: SentinelBundle) -> pd.DataFrame:
    """Clean and score a new CSV with the saved bundle.

    Flags use the *stored thresholds*, not a new top-N cut, so a new upload with
    a different anomaly rate is handled honestly instead of forcing 2 %.
    """
    df, audit = preprocess.clean(raw_df)
    rules = preprocess.rule_flags(df)
    for c in rules.columns:
        df[c] = rules[c]

    sc = df[df["scorable"]].copy()
    out_cols = [
        "source_row",
        "anomaly_type",
        "anomaly_score",
        "consensus_score",
        "review_priority",
        "priority_band",
        "flag_iforest",
        "flag_consensus",
        "n_models_flagging",
        "why_flagged",
        "top_drivers",
        "rare_attributes",
        "n_rare_attributes",
        "flag_process_unusual",
        "process_score",
        "flag_pce_residual",
        "pce_expected",
        "pce_residual",
        "pce_residual_z",
        "Voc",
        "Jsc",
        "FF",
        "PCE",
        "consistency_ratio",
        "is_known",
    ]
    if len(sc) == 0:
        df["anomaly_type"] = "Not scored"
        for c in out_cols:
            if c not in df.columns:
                df[c] = np.nan
        df["is_known"] = False
        return df

    X, Xs, _ = electrical_matrix(sc, scaler=bundle.elec_scaler)

    pct_frames = {}
    for name in bundle.detector_names:
        if name not in bundle.detectors:
            continue
        raw = _raw_score(name, bundle.detectors[name], X, Xs)
        pct = percentile_against(bundle.reference[name], raw)
        pct_frames[name] = pct
        sc[f"{name}_score"] = pct
        sc[f"flag_{name}"] = raw > bundle.thresholds[name]

    if not pct_frames:
        raise ValueError("Bundle contains no usable detectors")
    pct = pd.DataFrame(pct_frames, index=sc.index)
    sc["consensus_score"] = pct.mean(axis=1)
    sc["flag_consensus"] = sc["consensus_score"] > bundle.consensus_threshold
    flag_cols = [f"flag_{n}" for n in pct_frames]
    sc["n_models_flagging"] = sc[flag_cols].sum(axis=1)
    sc["model_agreement"] = sc["n_models_flagging"] / max(len(flag_cols), 1) * 100
    sc["anomaly_score"] = sc.get("iforest_score", sc["consensus_score"])

    # process / materials anomaly
    try:
        P = bundle.process_scaler.transform(bundle.process_encoder.transform_process(sc))
        praw = -bundle.process_model.score_samples(P)
        sc["process_score"] = percentile_against(bundle.process_reference, praw)
        sc["flag_process_unusual"] = praw > bundle.process_threshold
    except Exception:
        sc["process_score"] = 0.0
        sc["flag_process_unusual"] = False

    # expected PCE
    if bundle.pce_model is not None:
        try:
            sc["pce_expected"] = bundle.pce_model.predict(bundle.process_encoder.transform_model(sc))
            sc["pce_residual"] = sc["PCE"] - sc["pce_expected"]
            med = float(bundle.residual_med or 0.0)
            mad = float(bundle.residual_mad or 1.0)
            sc["pce_residual_z"] = (sc["pce_residual"] - med) / mad
            sc["flag_pce_residual"] = sc["pce_residual_z"].abs() > 3.5
        except Exception:
            sc["pce_expected"] = np.nan
            sc["pce_residual"] = np.nan
            sc["pce_residual_z"] = np.nan
            sc["flag_pce_residual"] = False
    else:
        sc["pce_expected"] = np.nan
        sc["pce_residual"] = np.nan
        sc["pce_residual_z"] = np.nan
        sc["flag_pce_residual"] = False
    sc["flag_rf_residual"] = sc["flag_pce_residual"]

    rare_txt, rare_n = rare_attributes(sc)
    sc["rare_attributes"], sc["n_rare_attributes"] = rare_txt, rare_n
    sc["why_flagged"] = explain_reasons(sc)
    primary = sc["flag_consensus"]
    sc["anomaly_type"] = classify_anomaly(sc, primary, sc["rule_any"], bundle.high_pce_threshold)
    pos = sc["flag_pce_residual"] & (sc["pce_residual"] > 0) & (sc["anomaly_type"] == "Normal")
    sc.loc[pos & ~sc["rule_any"], "anomaly_type"] = "Outstanding performer"
    sc.loc[pos & sc["rule_any"], "anomaly_type"] = "Suspect measurement"

    flagged_mask = sc["anomaly_type"].isin(
        ["Suspect measurement", "Outstanding performer", "Low / non-functional", "Unusual combination"]
    )
    try:
        sc["top_drivers"] = occlusion_drivers(
            X,
            _raw_score("iforest", bundle.detectors["iforest"], X, Xs),
            bundle.detectors["iforest"],
            ELEC_FEATURES,
            flagged_mask.to_numpy(),
            bundle.elec_medians,
            index=sc.index,
        )
    except Exception:
        sc["top_drivers"] = ""

    # priority: use the stored residual reference so new uploads are comparable
    residual_z = sc["pce_residual_z"]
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

    # is the record already part of the training data? (useful in live mode)
    known = set()
    if bundle.training.get("raw_signature"):
        known = set(bundle.training["raw_signature"])
    if known:
        sig = (
            sc["Voc"].round(4).astype(str)
            + "|"
            + sc["Jsc"].round(4).astype(str)
            + "|"
            + sc["FF"].round(4).astype(str)
            + "|"
            + sc["PCE"].round(4).astype(str)
        )
        sc["is_known"] = sig.isin(known)
    else:
        sc["is_known"] = False

    for c in [c for c in sc.columns if c not in df.columns]:
        df[c] = sc[c]
    for c in [c for c in df.columns if c.startswith("flag_")]:
        df[c] = df[c].astype("boolean").fillna(False).astype(bool)
    df["anomaly_type"] = df["anomaly_type"].fillna("Not scored")
    df["review_priority"] = pd.to_numeric(df["review_priority"], errors="coerce")
    df["priority_band"] = df["priority_band"].fillna("Not scored")
    df.loc[~df["scorable"], "priority_band"] = "Not scored"
    df["top_drivers"] = df["top_drivers"].fillna("")
    df["rare_attributes"] = df["rare_attributes"].fillna("")
    df["is_known"] = df.get("is_known", False)
    return df
