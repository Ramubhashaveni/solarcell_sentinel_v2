"""Dashboard smoke test: the app must render against the saved results."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "results" / "anomaly_results.csv").exists() or not (ROOT / "models" / "sentinel_bundle.joblib").exists(),
    reason="run run_pipeline.py first",
)


def test_app_renders_all_tabs():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    labels = [t.label for t in at.tabs]
    assert labels == [
        "Overview",
        "Review queue",
        "Explore",
        "Model lab",
        "Materials & process",
        "Data quality",
        "Score new data",
        "About / method",
    ]
    assert len(at.dataframe) >= 5


def test_demo_live_scoring():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
    demo = [b for b in at.button if "demo" in b.label.lower()]
    assert demo, "demo scoring button missing"
    at = demo[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Scored" in s.value for s in at.success)
