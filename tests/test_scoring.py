"""Checks that the saved bundle scores unseen rows without retraining."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel import preprocess, scoring

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Solar_Cell_data_set2.csv"
BUNDLE = ROOT / "models" / "sentinel_bundle.joblib"

pytestmark = pytest.mark.skipif(not BUNDLE.exists(), reason="run run_pipeline.py first")


@pytest.fixture(scope="module")
def bundle():
    return scoring.load_bundle(BUNDLE)


def test_bundle_metadata(bundle):
    assert bundle.version
    assert bundle.detector_names
    assert bundle.thresholds
    assert bundle.pce_model is not None
    assert bundle.training["n_train"] > 0


def test_score_new_raw_rows(bundle):
    raw = pd.read_csv(DATA, nrows=80, low_memory=False)
    out = scoring.score_new(raw, bundle)
    assert not out.empty
    for col in ["flag_consensus", "review_priority", "priority_band", "why_flagged", "top_drivers", "scorable", "is_known"]:
        assert col in out.columns
    assert out["review_priority"].loc[out["scorable"].astype(bool)].between(0, 100).all()
    assert out["flag_consensus"].dtype == bool
    # rows taken from the training file should be recognised
    assert out["is_known"].mean() > 0.5


def test_score_new_flags_corrupted_measurement(bundle):
    raw = pd.read_csv(DATA, nrows=5, low_memory=False)
    raw.loc[0, "JV_measured"] = True
    raw.loc[0, "JV_default_Voc"] = 1.10
    raw.loc[0, "JV_default_Jsc"] = 25.0
    raw.loc[0, "JV_default_FF"] = 0.80
    raw.loc[0, "JV_default_PCE"] = 45.0
    out = scoring.score_new(raw, bundle)
    row = out.loc[out["source_row"] == 0].iloc[0]
    assert row["PCE"] == pytest.approx(45.0)
    assert bool(row["rule_pce_above_sq_limit"])
    assert row["anomaly_type"] == "Suspect measurement"
    assert row["priority_band"] in {"Critical", "High", "Medium", "Low"}


def test_score_new_does_not_force_two_percent(bundle):
    raw = pd.read_csv(DATA, nrows=150, low_memory=False)
    # a clean subset should not be forced to the training flag rate
    clean = raw[
        raw["JV_measured"].astype(str).str.lower().isin(["true", "1"])
        & raw[["JV_default_Voc", "JV_default_Jsc", "JV_default_FF", "JV_default_PCE"]].notna().all(axis=1)
    ]
    if len(clean) < 20:
        pytest.skip("not enough complete rows in the sample")
    out = scoring.score_new(clean, bundle)
    assert out["flag_consensus"].sum() <= max(2, int(np.ceil(0.05 * len(out))))
