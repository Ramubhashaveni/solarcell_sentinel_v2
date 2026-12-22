"""The dashboard motion layer must exist and stay accessible."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "assets" / "style.css").read_text()


def test_motion_layer_present():
    for token in [
        "@keyframes rise",
        "@keyframes hero-drift",
        "@keyframes sheen",
        "@keyframes pulse-dot",
        '[data-testid="stColumn"]',
        ".kpi:hover",
        '[data-testid="stPlotlyChart"]',
    ]:
        assert token in CSS, f"missing motion rule: {token}"


def test_3d_layer_present():
    for token in [
        "@keyframes cube-spin",
        "transform-style: preserve-3d",
        ".hero > .lattice",
        "perspective: 900px",
        "rotateX(-18deg) rotateY(-24deg)",
        "rotateX(5deg) rotateY(-4deg)",
    ]:
        assert token in CSS, f"missing 3D rule: {token}"
    # the hero cell is decorative
    html = (ROOT / "app.py").read_text()
    assert 'class="lattice" aria-hidden="true"' in html
    assert html.count('class="atom ') == 8


def test_motion_respects_reduced_motion():
    assert "prefers-reduced-motion: reduce" in CSS
    # the guard must neutralise animation and transition durations
    guard = CSS.split("prefers-reduced-motion: reduce", 1)[1]
    assert "animation-duration" in guard
    assert "transition-duration" in guard
    assert ".hero > .lattice .cube" in guard
