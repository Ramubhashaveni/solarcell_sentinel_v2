"""Fast checks for the cleaning, derived-metric and physics-rule stage."""
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel import preprocess

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Solar_Cell_data_set2.csv"


def _raw(n=400):
    return pd.read_csv(DATA, nrows=n, low_memory=False)


def test_clean_audit_and_scorable_flags():
    raw = _raw(400)
    df, audit = preprocess.clean(raw)
    assert len(df) <= len(raw)
    assert {"scorable", "why_not_scorable", "PCE_calc", "log_consistency"}.issubset(df.columns)
    assert audit["rows_scorable"] + audit["rows_not_scorable"] == len(df)
    # every scorable row must have the four electrical metrics
    sc = df[df.scorable]
    assert sc[["Voc", "Jsc", "FF", "PCE"]].notna().all().all()


def test_derived_metric_from_identity():
    raw = _raw(1)
    raw.loc[0, "JV_measured"] = True
    raw.loc[0, "JV_default_Voc"] = 1.0
    raw.loc[0, "JV_default_Jsc"] = 20.0
    raw.loc[0, "JV_default_FF"] = 0.70
    raw.loc[0, "JV_default_PCE"] = np.nan
    df, audit = preprocess.clean(raw)
    if df.loc[0, "scorable"]:
        assert abs(df.loc[0, "PCE"] - 14.0) < 1e-6
        assert bool(df.loc[0, "metric_derived"])


def test_rules_are_graded_and_internally_consistent():
    raw = _raw(1200)
    df, _ = preprocess.clean(raw)
    rules = preprocess.rule_flags(df)
    expected = {
        "rule_pce_above_sq_limit",
        "rule_voc_implausible",
        "rule_jsc_implausible",
        "rule_ff_out_of_range",
        "rule_inconsistent_pce",
        "rule_negative_pce",
        "rule_any",
        "rule_hard_any",
        "rule_severity",
    }
    assert expected.issubset(rules.columns)
    sc = df.scorable
    if sc.any():
        hard = rules.loc[sc, [c for c in rules.columns if c.startswith("rule_") and c not in ("rule_any", "rule_hard_any", "rule_severity")]]
        assert (rules.loc[sc, "rule_any"] >= hard.any(axis=1)).all()
        assert rules.loc[sc, "rule_severity"].between(0, 1).all()


def test_impossible_pce_is_flagged():
    raw = _raw(1)
    raw.loc[0, "JV_measured"] = True
    raw.loc[0, "JV_default_Voc"] = 1.10
    raw.loc[0, "JV_default_Jsc"] = 25.0
    raw.loc[0, "JV_default_FF"] = 0.80
    raw.loc[0, "JV_default_PCE"] = 45.0  # above the single-junction limit
    df, _ = preprocess.clean(raw)
    rules = preprocess.rule_flags(df)
    assert bool(rules.loc[0, "rule_pce_above_sq_limit"])
    assert bool(rules.loc[0, "rule_any"])
    assert bool(rules.loc[0, "rule_hard_any"])
