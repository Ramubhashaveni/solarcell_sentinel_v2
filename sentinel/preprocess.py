"""Stage 1-2: load, inspect, validate and clean the solar-cell experiment records.

The module deliberately keeps the raw columns and records every cleaning
decision in an audit dictionary. An "impossible" electrical value is never
deleted: it is exactly what the review workflow should surface.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import CATEGORICAL_COLUMNS, ELECTRICAL_COLUMNS, LIMITS

ELEC = ELECTRICAL_COLUMNS
CAT_COLS = CATEGORICAL_COLUMNS
LIMITS = LIMITS

_PROCESS_TEXT_LIMITS = {
    "thickness_nm": (5, 5000),
    "anneal_temp_C": (20, 400),
    "anneal_time_min": (0, 1440),
    "backcontact_thick_nm": (1, 20000),
}


def _numbers(value) -> List[float]:
    """All numbers found in a free-text cell, e.g. 'Unknown >> 100.0' -> [100.0]."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [float(x) for x in re.findall(r"\d+\.?\d*", str(value))]


def _mean_nums(value) -> float:
    n = _numbers(value)
    return float(np.mean(n)) if n else np.nan


def _sum_nums(value) -> float:
    n = _numbers(value)
    return float(np.sum(n)) if n else np.nan


def _final_step_max(value) -> float:
    """For multi-step cells ('A >> B') use the LAST step that has a number."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    for step in reversed(str(value).split(">>")):
        n = _numbers(step)
        if n:
            return float(max(n))
    return np.nan


def _as_bool(series: pd.Series) -> pd.Series:
    """Robust boolean conversion for CSVs where booleans may be text."""
    if series.dtype == bool:
        return series.astype("boolean").fillna(False).astype(bool)
    text = series.astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "yes", "y", "t"})


def load_raw(path_or_buffer) -> pd.DataFrame:
    """Read a CSV while removing a possible BOM and accidental index columns."""
    df = pd.read_csv(path_or_buffer, low_memory=False)
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    drop = [c for c in df.columns if c.lower().startswith("unnamed:")]
    if drop:
        df = df.drop(columns=drop)
    return df


def inspect(df: pd.DataFrame) -> dict:
    """Stage 1: shape, dtypes, missing values, duplicates."""
    missing = df.isna().sum()
    jv = _as_bool(df["JV_measured"]) if "JV_measured" in df.columns else pd.Series(True, index=df.index)
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "missing": missing[missing > 0].sort_values(ascending=False).to_dict(),
        "jv_not_measured": int((~jv).sum()),
        "n_columns_with_missing": int((missing > 0).sum()),
        "share_complete_rows": float((~df.isna().any(axis=1)).mean()),
    }


def quality_report(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Human-readable data-quality issues with counts, severity and treatment."""
    rows = []
    n = len(df_raw)

    def add(column, issue, count, severity, action):
        rows.append(
            dict(
                column=column,
                issue=issue,
                count=int(count),
                share=float(count / n) if n else 0.0,
                severity=severity,
                action=action,
            )
        )

    dup = int(df_raw.duplicated().sum())
    add("(all columns)", "Exact duplicate rows", dup, "medium", "Remove, keep first")

    for c in ELECTRICAL_COLUMNS:
        if c in df_raw.columns:
            add(c, "Missing value", int(df_raw[c].isna().sum()), "high", "Recover from PCE identity when possible")

    if "JV_measured" in df_raw.columns:
        add("JV_measured", "J-V curve not measured", int((~_as_bool(df_raw["JV_measured"])).sum()), "high", "Mark 'Not scored'")

    if "JV_default_FF" in df_raw.columns:
        ff = pd.to_numeric(df_raw["JV_default_FF"], errors="coerce")
        add("JV_default_FF", "Fill factor stored as percent (1-100)", int(((ff > 1) & (ff <= 100)).sum()), "medium", "Divide by 100")
        add("JV_default_FF", "Fill factor above 1 after rescale", int((ff > 100).sum()), "high", "Keep and flag by rule")

    for c, bound in [
        ("JV_default_Voc", LIMITS["VOC_MAX"]),
        ("JV_default_Jsc", LIMITS["JSC_MAX"]),
        ("JV_default_PCE", LIMITS["PCE_MAX"]),
    ]:
        if c in df_raw.columns:
            v = pd.to_numeric(df_raw[c], errors="coerce")
            add(c, f"Above physical limit ({bound:g})", int((v > bound).sum()), "high", "Keep and flag by rule")
            add(c, "Negative value", int((v < 0).sum()), "high", "Keep and flag by rule")

    for c in [
        "Perovskite_thickness",
        "Perovskite_deposition_thermal_annealing_temperature",
        "Perovskite_deposition_thermal_annealing_time",
        "Backcontact_thickness_list",
    ]:
        if c in df_raw.columns:
            numericish = df_raw[c].astype(str).str.contains(r"\d", regex=True, na=False)
            add(c, "Stored as free text / multi-step", int(numericish.sum()), "medium", "Parse with regular expression")

    for c in [
        "Perovskite_thickness",
        "Perovskite_additives_compounds",
        "Perovskite_additives_concentrations",
    ]:
        if c in df_raw.columns:
            add(c, "High missingness", int(df_raw[c].isna().sum()), "medium", "Keep; median-fill only inside models")

    out = pd.DataFrame(rows)
    return out.sort_values(["severity", "count"], ascending=[True, False]).reset_index(drop=True)


def _composition_family(comp: str, a_ions: str = "", b_ions: str = "", c_ions: str = "") -> str:
    text = " ".join(str(x) for x in (comp, a_ions, b_ions, c_ions)).upper()
    has_sn = "SN" in text
    has_pb = "PB" in text
    if has_sn and not has_pb:
        return "Tin-based (Pb-free)"
    if has_sn and has_pb:
        return "Sn-Pb mixed"
    if "CS" in text and not any(x in text for x in ("MA", "FA")):
        return "All-inorganic"
    if "MA" in text and "FA" in text:
        return "Mixed cation"
    if "FA" in text:
        return "FA-based"
    if "MA" in text:
        return "MA-based"
    return "Other / unknown"


def clean(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Stage 2: returns (clean_df, audit_dict). The audit records every decision."""
    audit: Dict = {}
    df = df_raw.copy()
    df.insert(0, "source_row", np.arange(len(df)))  # trace back to the original CSV row

    # --- duplicates ---------------------------------------------------------------------------
    dup_mask = df.drop(columns="source_row").duplicated(keep="first")
    audit["duplicates_removed"] = int(dup_mask.sum())
    df = df[~dup_mask].reset_index(drop=True)

    # --- categorical text: missing -> 'Unknown' ------------------------------------------------
    for c in CAT_COLS:
        if c not in df.columns:
            df[c] = "Unknown"
        s = df[c].fillna("Unknown").astype(str).str.strip()
        s = s.str.replace(r"\s+", " ", regex=True)
        s = s.mask(s.str.lower().isin({"", "nan", "none", "null", "na"}), "Unknown")
        df[c] = s

    # --- process numerics stored as text --------------------------------------------------------
    df["thickness_nm"] = df.get("Perovskite_thickness", pd.Series(np.nan, index=df.index)).map(_mean_nums)
    df["anneal_temp_C"] = df.get(
        "Perovskite_deposition_thermal_annealing_temperature", pd.Series(np.nan, index=df.index)
    ).map(_final_step_max)
    df["anneal_time_min"] = df.get(
        "Perovskite_deposition_thermal_annealing_time", pd.Series(np.nan, index=df.index)
    ).map(_final_step_max)
    df["backcontact_thick_nm"] = df.get(
        "Backcontact_thickness_list", pd.Series(np.nan, index=df.index)
    ).map(_sum_nums)

    n_bad = {}
    for col, (lo, hi) in _PROCESS_TEXT_LIMITS.items():
        bad = (df[col] < lo) | (df[col] > hi)
        n_bad[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    audit["process_values_out_of_range_set_nan"] = n_bad

    df["thickness_missing"] = df["thickness_nm"].isna()
    df["anneal_temp_missing"] = df["anneal_temp_C"].isna()
    df["backcontact_missing"] = df["backcontact_thick_nm"].isna()
    df["has_additive"] = ~df["Perovskite_additives_compounds"].isin(["Unknown", "Undoped"])
    df["n_layers"] = df.get("Cell_stack_sequence", pd.Series("", index=df.index)).astype(str).str.count(r"\|") + 1
    df["quenching"] = _as_bool(df.get("Perovskite_deposition_quenching_induced_crystallisation", pd.Series(False, index=df.index)))
    df["encapsulated"] = _as_bool(df.get("Encapsulation", pd.Series(False, index=df.index)))
    steps = pd.to_numeric(df.get("Perovskite_deposition_number_of_deposition_steps", 1), errors="coerce")
    df["n_dep_steps"] = steps.fillna(steps.median() if steps.notna().any() else 1).astype(int)

    # layer / transport-layer presence
    htl = df["HTL_stack_sequence"].str.lower()
    etl = df["ETL_stack_sequence"].str.lower()
    df["has_htl"] = ~htl.isin({"unknown", "none", "no htl"})
    df["has_etl"] = ~etl.isin({"unknown", "none", "no etl"})
    df["process_complexity"] = df["n_layers"] + df["n_dep_steps"]

    # composition families (useful for enrichment and dashboard cohorts)
    df["composition_family"] = [
        _composition_family(c, a, b, cc)
        for c, a, b, cc in zip(
            df["Perovskite_composition_short_form"],
            df["Perovskite_composition_a_ions"],
            df["Perovskite_composition_b_ions"],
            df["Perovskite_composition_c_ions"],
        )
    ]

    # --- electrical metrics ---------------------------------------------------------------------
    voc, jsc, ff, pce = (pd.to_numeric(df[c], errors="coerce").copy() for c in ELEC)
    rescaled = (ff > 1) & (ff <= 100)  # FF stored as a percentage in a few rows
    ff[rescaled] = ff[rescaled] / 100.0
    audit["ff_rescaled_from_percent"] = int(rescaled.sum())

    # A missing metric can be recovered from PCE[%] = Voc[V] * Jsc[mA/cm2] * FF (1 sun)
    derived = pd.Series("", index=df.index)

    def _fill(series, name, candidate, ok):
        m = series.isna() & candidate.notna() & ok(candidate)
        series[m] = candidate[m]
        derived[m] = name

    with np.errstate(divide="ignore", invalid="ignore"):
        _fill(pce, "PCE", voc * jsc * ff, lambda x: (x >= 0) & (x <= 40))
        _fill(jsc, "Jsc", pce / (voc * ff), lambda x: (x >= 0) & (x <= 40))
        _fill(voc, "Voc", pce / (jsc * ff), lambda x: (x >= 0) & (x <= 2))
        _fill(ff, "FF", pce / (voc * jsc), lambda x: (x >= 0) & (x <= 1))
    audit["metrics_derived_from_identity"] = {k: int(v) for k, v in derived[derived != ""].value_counts().items()}
    df["Voc"], df["Jsc"], df["FF"], df["PCE"] = voc, jsc, ff, pce
    df["metric_derived"] = derived

    # --- engineered electrical features ---------------------------------------------------------
    df["PCE_calc"] = df["Voc"] * df["Jsc"] * df["FF"]
    df["consistency_ratio"] = df["PCE_calc"] / df["PCE"].where(df["PCE"] > 0.5)
    df["log_consistency"] = np.log(df["consistency_ratio"].clip(0.01, 100)).fillna(0.0)
    df["consistency_abs"] = df["log_consistency"].abs()
    df["PCE_limit_ratio"] = df["PCE"] / LIMITS["PCE_MAX"]
    df["FF_gap"] = 1.0 - df["FF"]
    df["power_density"] = df["Voc"] * df["Jsc"]  # mW/cm2 at 1 sun before FF

    # --- which rows can be scored? --------------------------------------------------------------
    jv_measured = _as_bool(df.get("JV_measured", pd.Series(True, index=df.index)))
    complete = df[["Voc", "Jsc", "FF", "PCE"]].notna().all(axis=1)
    df["scorable"] = jv_measured & complete

    missing_metrics = df[["Voc", "Jsc", "FF", "PCE"]].isna().apply(
        lambda r: ", ".join(r.index[i] for i in np.where(r.to_numpy())[0]), axis=1
    )
    df["why_not_scorable"] = np.where(
        ~jv_measured,
        "J-V curve not measured",
        np.where(complete, "", "Missing " + missing_metrics),
    )

    audit["rows_after_dedup"] = int(len(df))
    audit["rows_scorable"] = int(df["scorable"].sum())
    audit["rows_not_scorable"] = int((~df["scorable"]).sum())
    audit["unscorable_reasons"] = df.loc[~df["scorable"], "why_not_scorable"].value_counts().head(10).to_dict()
    audit["composition_family_counts"] = df["composition_family"].value_counts().to_dict()
    return df, audit


def rule_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Physics/consistency rules. These are *suspect measurement* indicators, not ML output."""
    L = LIMITS
    r = pd.DataFrame(index=df.index)
    r["rule_pce_above_sq_limit"] = df["PCE"] > L["PCE_MAX"]
    r["rule_voc_implausible"] = (df["Voc"] > L["VOC_MAX"]) | (df["Voc"] < 0)
    r["rule_jsc_implausible"] = (df["Jsc"] > L["JSC_MAX"]) | (df["Jsc"] < 0)
    r["rule_ff_out_of_range"] = (df["FF"] > 1) | (df["FF"] < 0)
    r["rule_inconsistent_pce"] = (df["PCE"] > 1) & ((df["consistency_ratio"] - 1).abs() > L["CONSISTENCY_TOL"])
    r["rule_negative_pce"] = df["PCE"] < 0
    r["rule_any"] = r.any(axis=1)

    hard_cols = [
        "rule_pce_above_sq_limit",
        "rule_voc_implausible",
        "rule_jsc_implausible",
        "rule_ff_out_of_range",
        "rule_negative_pce",
    ]
    r["rule_hard_any"] = r[hard_cols].any(axis=1)
    # 0-1 severity, used by the review-priority score
    consistency_excess = ((df["consistency_ratio"] - 1).abs() - L["CONSISTENCY_TOL"]).clip(lower=0) / L["CONSISTENCY_TOL"]
    r["rule_severity"] = np.where(
        r["rule_hard_any"], 1.0, np.where(r["rule_inconsistent_pce"], consistency_excess.clip(0, 1), 0.0)
    )
    return r
