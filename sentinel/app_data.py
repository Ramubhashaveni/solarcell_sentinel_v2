"""Data-access and filter helpers for the dashboard (kept out of app.py for testing)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from .config import RESULTS_DIR, TYPE_COLORS
from .review import ReviewStore


def dataset_id(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha1()
    h.update(p.name.encode())
    h.update(str(p.stat().st_size).encode())
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def dataset_id_from_bytes(data: bytes, name: str = "upload.csv") -> str:
    h = hashlib.sha1()
    h.update(name.encode())
    h.update(data)
    return h.hexdigest()[:12]


def load_results(results_dir: str | Path = RESULTS_DIR) -> Tuple[pd.DataFrame, dict]:
    results_dir = Path(results_dir)
    df = pd.read_csv(results_dir / "anomaly_results.csv", low_memory=False)
    summary = {}
    if (results_dir / "summary.json").exists():
        summary = json.loads((results_dir / "summary.json").read_text())
    df["anomaly_type"] = df["anomaly_type"].fillna("Not scored")
    df["is_flagged"] = ~df["anomaly_type"].isin(["Normal", "Not scored"])
    if "priority_band" not in df.columns:
        df["priority_band"] = "Low"
    df.loc[~df["scorable"].astype(bool), "priority_band"] = "Not scored"
    for c in ["PCE", "Voc", "Jsc", "FF", "anomaly_score", "consensus_score", "review_priority", "pce_expected", "pce_residual"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df, summary


def attach_reviews(df: pd.DataFrame, store: ReviewStore, ds_id: str) -> pd.DataFrame:
    reviews = store.all(ds_id)
    if reviews.empty:
        out = df.copy()
        out["review_status"] = "Unreviewed"
        out["review_note"] = ""
        out["reviewer"] = ""
        out["reviewed_at"] = ""
        return out
    out = df.merge(reviews, on="source_row", how="left", suffixes=("", "_review"))
    out["review_status"] = out["status"].fillna("Unreviewed")
    out["review_note"] = out["note"].fillna("")
    out["reviewer"] = out["reviewer"].fillna("")
    out["reviewed_at"] = out["updated_at"].fillna("")
    return out.drop(columns=[c for c in ["status", "note", "updated_at"] if c in out.columns])


def filter_records(
    df: pd.DataFrame,
    types: Optional[Iterable[str]] = None,
    priority_bands: Optional[Iterable[str]] = None,
    architectures: Optional[Iterable[str]] = None,
    compositions: Optional[Iterable[str]] = None,
    pce_range: Optional[Tuple[float, float]] = None,
    min_priority: float = 0.0,
    min_models: int = 0,
    review_statuses: Optional[Iterable[str]] = None,
    only_flagged: bool = False,
    search: str = "",
    scored_only: bool = False,
) -> pd.DataFrame:
    f = df
    if types is not None:
        types = list(types)
        if types:
            f = f[f["anomaly_type"].isin(types)]
    if priority_bands is not None:
        bands = list(priority_bands)
        if bands:
            f = f[f["priority_band"].isin(bands)]
    if architectures is not None:
        archs = list(architectures)
        if archs:
            f = f[f["Cell_architecture"].isin(archs)]
    if compositions:
        f = f[f["Perovskite_composition_short_form"].isin(list(compositions))]
    if pce_range is not None and "PCE" in f.columns:
        lo, hi = pce_range
        f = f[f["PCE"].between(lo, hi) | f["PCE"].isna()]
    if min_priority and "review_priority" in f.columns:
        f = f[f["review_priority"].fillna(0) >= min_priority]
    if min_models and "n_models_flagging" in f.columns:
        f = f[f["n_models_flagging"].fillna(0) >= min_models]
    if review_statuses is not None and "review_status" in f.columns:
        statuses = list(review_statuses)
        if statuses:
            f = f[f["review_status"].isin(statuses)]
    if only_flagged:
        f = f[f["is_flagged"]]
    if scored_only and "scorable" in f.columns:
        f = f[f["scorable"].astype(bool)]
    if search and search.strip():
        q = search.strip().lower()
        hay = (
            f["Perovskite_composition_short_form"].fillna("").astype(str) + " "
            + f["Cell_architecture"].fillna("").astype(str) + " "
            + f.get("composition_family", pd.Series("", index=f.index)).fillna("").astype(str) + " "
            + f.get("why_flagged", pd.Series("", index=f.index)).fillna("").astype(str) + " "
            + f["source_row"].astype(str)
        ).str.lower()
        f = f[hay.str.contains(q, regex=False)]
    return f


def kpis(all_df: pd.DataFrame, filtered: pd.DataFrame) -> Dict[str, object]:
    scored = all_df[all_df["scorable"].astype(bool)]
    reviewed = (all_df["review_status"] != "Unreviewed").sum() if "review_status" in all_df.columns else 0
    return {
        "records": len(all_df),
        "scored": len(scored),
        "flagged": int(all_df["is_flagged"].sum()),
        "matching": len(filtered),
        "critical": int((all_df["priority_band"] == "Critical").sum()),
        "median_pce": float(filtered["PCE"].median()) if len(filtered) and filtered["PCE"].notna().any() else float("nan"),
        "reviewed": int(reviewed),
        "review_progress": float(reviewed / max(int(all_df["is_flagged"].sum()), 1)),
    }


def nearest_neighbors(df: pd.DataFrame, row: pd.Series, n: int = 6) -> pd.DataFrame:
    cols = ["Voc", "Jsc", "FF", "PCE"]
    data = df.dropna(subset=cols).copy()
    if data.empty:
        return data
    target = row[cols].to_numpy(float)
    X = data[cols].to_numpy(float)
    Xs = np.clip(RobustScaler().fit_transform(X), -15, 15)
    t = np.clip((target - np.nanmedian(X, axis=0)) / (np.nanpercentile(X, 75, axis=0) - np.nanpercentile(X, 25, axis=0) + 1e-9), -15, 15)
    d = np.linalg.norm(Xs - t, axis=1)
    data["distance"] = d
    data = data[data["source_row"] != row.get("source_row")]
    return data.sort_values("distance").head(n)


def composition_options(df: pd.DataFrame, top: int = 60) -> List[str]:
    if "Perovskite_composition_short_form" not in df.columns:
        return []
    return df["Perovskite_composition_short_form"].value_counts().head(top).index.tolist()


def type_counts(df: pd.DataFrame) -> pd.DataFrame:
    out = df["anomaly_type"].value_counts().rename_axis("type").reset_index(name="records")
    out["color"] = out["type"].map(TYPE_COLORS).fillna("#94A3B8")
    return out


def priority_counts(df: pd.DataFrame) -> pd.DataFrame:
    order = ["Critical", "High", "Medium", "Low"]
    out = df["priority_band"].value_counts().reindex(order).fillna(0).astype(int).rename_axis("band").reset_index(name="records")
    return out


def review_progress(df: pd.DataFrame) -> pd.DataFrame:
    if "review_status" not in df.columns:
        return pd.DataFrame(columns=["status", "records"])
    return df["review_status"].value_counts().rename_axis("status").reset_index(name="records")
