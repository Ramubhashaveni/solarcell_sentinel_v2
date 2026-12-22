"""Central configuration for SolarCell Sentinel.

Keeping thresholds, paths and presentation constants in one place makes the
pipeline reproducible and lets the dashboard use exactly the same definitions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Solar_Cell_data_set2.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
MODELS_DIR = ROOT / "models"
BUNDLE_PATH = MODELS_DIR / "sentinel_bundle.joblib"
REVIEW_DB = ROOT / "results" / "reviews.sqlite"

SEED = 42
VERSION = "2.0.0"

# Physical plausibility limits. These define *suspect measurement* indicators,
# not ground truth. Edit here to change the rules everywhere (pipeline + app).
LIMITS = dict(
    PCE_MAX=33.7,       # Shockley-Queisser limit for a single junction (%)
    VOC_MAX=1.7,        # V
    JSC_MAX=35.0,       # mA/cm2
    CONSISTENCY_TOL=0.20,
)

ELECTRICAL_COLUMNS = ["JV_default_Voc", "JV_default_Jsc", "JV_default_FF", "JV_default_PCE"]

CATEGORICAL_COLUMNS: List[str] = [
    "Cell_architecture",
    "Substrate_stack_sequence",
    "ETL_stack_sequence",
    "ETL_deposition_procedure",
    "Perovskite_composition_a_ions",
    "Perovskite_composition_b_ions",
    "Perovskite_composition_c_ions",
    "Perovskite_composition_short_form",
    "Perovskite_additives_compounds",
    "Perovskite_deposition_procedure",
    "Perovskite_deposition_solvents",
    "HTL_stack_sequence",
    "HTL_deposition_procedure",
    "Backcontact_stack_sequence",
    "Backcontact_deposition_procedure",
    "Encapsulation_stack_sequence",
]

# Categorical columns used for the "uncommon material/process combination" model.
PROCESS_CATEGORICAL: List[str] = [
    "Cell_architecture",
    "Substrate_stack_sequence",
    "ETL_stack_sequence",
    "ETL_deposition_procedure",
    "Perovskite_composition_a_ions",
    "Perovskite_composition_b_ions",
    "Perovskite_composition_c_ions",
    "Perovskite_composition_short_form",
    "Perovskite_additives_compounds",
    "Perovskite_deposition_procedure",
    "Perovskite_deposition_solvents",
    "HTL_stack_sequence",
    "HTL_deposition_procedure",
    "Backcontact_stack_sequence",
    "Backcontact_deposition_procedure",
    "Encapsulation_stack_sequence",
]

PROCESS_NUMERIC: List[str] = [
    "thickness_nm",
    "anneal_temp_C",
    "anneal_time_min",
    "backcontact_thick_nm",
    "n_dep_steps",
    "n_layers",
    "quenching",
    "encapsulated",
    "has_additive",
    "has_htl",
    "has_etl",
    "thickness_missing",
    "anneal_temp_missing",
    "backcontact_missing",
]

# Columns returned by the pipeline and shown by default in the app.
RESULT_COLUMNS: List[str] = [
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
    "flag_lof",
    "flag_ocsvm",
    "flag_ae",
    "flag_elliptic",
    "Voc",
    "Jsc",
    "FF",
    "PCE",
    "PCE_calc",
    "consistency_ratio",
    "metric_derived",
    "pce_expected",
    "pce_residual",
    "pce_residual_z",
    "flag_pce_residual",
    "kmeans_cluster",
    "kmeans_dist",
]

TYPE_COLORS: Dict[str, str] = {
    "Normal": "#94A3B8",
    "Suspect measurement": "#E45756",
    "Outstanding performer": "#2A9D8F",
    "Low / non-functional": "#F4A261",
    "Unusual combination": "#7C5CBF",
    "Not scored": "#CBD5E1",
}

PRIORITY_COLORS: Dict[str, str] = {
    "Critical": "#B91C1C",
    "High": "#EA580C",
    "Medium": "#D97706",
    "Low": "#0F766E",
}

DETECTOR_LABELS: Dict[str, str] = {
    "iforest": "Isolation Forest",
    "lof": "Local Outlier Factor",
    "ocsvm": "One-Class SVM",
    "ae": "Autoencoder",
    "elliptic": "Robust covariance",
}

TYPE_HELP: Dict[str, str] = {
    "Suspect measurement": (
        "Breaks a physics/consistency rule (PCE != Voc x Jsc x FF, PCE above the "
        "single-junction limit, or an implausible value). Verify against the source paper first."
    ),
    "Outstanding performer": (
        "Reported PCE is far above what its materials and process predict, and no "
        "rule is violated. A candidate for a genuinely interesting result - check certification, "
        "hysteresis and active area."
    ),
    "Low / non-functional": (
        "Flagged with PCE < 1 %. Dead or badly broken devices, or a failed experiment."
    ),
    "Unusual combination": (
        "Flagged, values are plausible, but the electrical recipe combination is rare. "
        "Often exotic materials rather than an error."
    ),
    "Normal": "Not flagged by the current detector.",
    "Not scored": "J-V not measured or electrical values missing, so no electrical score.",
}

REVIEW_STATUSES = ["Unreviewed", "Confirmed error", "Interesting result", "Valid / expected", "Needs source paper"]
PRIORITY_BANDS = ["Critical", "High", "Medium", "Low"]


@dataclass(frozen=True)
class PipelineConfig:
    """Everything that changes a pipeline run."""

    contamination: float = 0.02
    seed: int = SEED
    n_estimators: int = 400
    heavy: bool = True
    make_figures: bool = True
    sample: int | None = None
    output_dir: str = str(RESULTS_DIR)
    version: str = VERSION

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_CONFIG = PipelineConfig()

# Presentation defaults shared by pipeline figures and the app.
PLOTLY_TEMPLATE = "plotly_white"
FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
