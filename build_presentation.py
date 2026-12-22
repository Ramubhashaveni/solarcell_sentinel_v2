"""Build the 25-slide SolarCell Sentinel v2 presentation.

Run after ``run_pipeline.py`` so results/, figures/ and the dashboard screenshots exist.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).parent
FIG = ROOT / "figures"
SHOTS = ROOT / "assets" / "screenshots"
OUT = ROOT / "SolarCell_Sentinel_Presentation.pptx"
CHART_DIR = ROOT / "assets" / "presentation"

# palette ---------------------------------------------------------------------------------------
NAVY = RGBColor(0x0B, 0x22, 0x39)
NAVY2 = RGBColor(0x12, 0x3E, 0x5C)
INK = RGBColor(0x0F, 0x17, 0x2A)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LINE = RGBColor(0xE2, 0xE8, 0xF0)
BG = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ACCENT = RGBColor(0x2A, 0x6F, 0x97)
ACCENT_L = RGBColor(0xE6, 0xF0, 0xF6)
VIOLET = RGBColor(0x6D, 0x5B, 0xD0)
VIOLET_L = RGBColor(0xEE, 0xEB, 0xFA)
DANGER = RGBColor(0xD1, 0x49, 0x5B)
DANGER_L = RGBColor(0xFB, 0xEA, 0xEC)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
TEAL_L = RGBColor(0xE6, 0xF4, 0xF2)
AMBER = RGBColor(0xB4, 0x7E, 0x00)
AMBER_L = RGBColor(0xFD, 0xF3, 0xD8)
SLATE = RGBColor(0x33, 0x41, 0x55)

FONT = "Calibri"
W, H = 13.333, 7.5


def rgb(hexstr: str) -> RGBColor:
    h = hexstr.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def load_summary() -> dict:
    return json.loads((ROOT / "results" / "summary.json").read_text())


S = load_summary()
I = S["inspection"]
A = S["cleaning_audit"]
D = S["detection"]
TYPES = S["anomaly_type_counts"]
BANDS = S["priority_band_counts"]
RULES = S["rule_flag_counts"]
RULE = S["consensus_vs_rules"]
ABL = S["consistency_ablation"]
STAB = S["iforest_seed_stability_jaccard"]
CS = S["contamination_sensitivity"]
J = S["model_overlap_jaccard"]
RR = S["rf_residual_flags"]
KMEANS = S["kmeans_flag_share_by_cluster"]
PCE_ALL = D.get("pce_metrics_all", {})
RF = PCE_ALL.get("RandomForest", D.get("pce_metrics", {}))
HGB = PCE_ALL.get("HistGradientBoosting", {})
OUTP = pd.read_csv(ROOT / "results" / "outstanding_performers.csv")
ENR = pd.read_csv(ROOT / "results" / "enrichment_flagged_iforest.csv")
DM = pd.read_csv(ROOT / "results" / "detector_metrics.csv")
DM = DM[DM.label == "rule_any"].copy()
SC = pd.read_csv(ROOT / "results" / "anomaly_results.csv", low_memory=False)
SC = SC[SC.scorable]


# ------------------------------------------------------------------------------------------------
# chart helpers
# ------------------------------------------------------------------------------------------------
def make_composition_chart() -> Path:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    path = CHART_DIR / "composition_families.png"
    data = pd.Series(A["composition_family_counts"]).sort_values()
    colors = []
    for name in data.index:
        if "Tin" in name:
            colors.append("#D1495B")
        elif name == "MA-based":
            colors.append("#2A6F97")
        elif name == "Mixed cation":
            colors.append("#6D5BD0")
        elif name == "All-inorganic":
            colors.append("#0F766E")
        elif name == "FA-based":
            colors.append("#B47E00")
        else:
            colors.append("#94A3B8")
    fig, ax = plt.subplots(figsize=(6.2, 3.7), dpi=220)
    bars = ax.barh(data.index, data.values, color=colors, height=0.64)
    for b, v in zip(bars, data.values):
        ax.text(v + max(data.values) * 0.015, b.get_y() + b.get_height() / 2,
                f"{v:,}", va="center", ha="left", fontsize=8.6, color="#334155", fontweight="bold")
    ax.set_xlim(0, max(data.values) * 1.18)
    ax.set_xlabel("")
    ax.tick_params(axis="y", labelsize=8.8, colors="#334155", length=0)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    for sp in ["top", "right", "bottom"]:
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.grid(False)
    for lbl in ax.get_yticklabels():
        lbl.set_fontname("Arial")
    fig.tight_layout(pad=0.3)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


COMP_CHART = make_composition_chart()


# ------------------------------------------------------------------------------------------------
# low-level helpers
# ------------------------------------------------------------------------------------------------
def new_slide(bg=BG):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    rect.fill.solid()
    rect.fill.fore_color.rgb = bg
    rect.line.fill.background()
    rect.shadow.inherit = False
    return s


def text(slide, value, x, y, w, h, size=15, color=INK, bold=False, italic=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.0, font=FONT, margins=0):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margins)
    tf.margin_top = tf.margin_bottom = Inches(0)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = spacing
    r = p.add_run()
    r.text = value
    f = r.font
    f.name = font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color
    return tb


def rich_runs(p, value, size, color, bold=False, font=FONT):
    parts = value.split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run()
        r.text = part
        f = r.font
        f.name = font
        f.size = Pt(size)
        f.bold = bold or (i % 2 == 1)
        f.color.rgb = color


def bullets(slide, items, x, y, w, h, size=14, color=INK, bullet_color=ACCENT,
            gap=7, spacing=1.05, bullet="•  "):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = spacing
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = bullet
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.color.rgb = bullet_color
        rich_runs(p, item, size, color)
    return tb


def card(slide, x, y, w, h, fill=WHITE, line=LINE, radius=0.06, line_w=0.8):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(line_w)
    sh.shadow.inherit = False
    return sh


def accent_bar(slide, x, y, w, h, color=ACCENT):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.5
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def kpi(slide, x, y, w, h, value, label, sub="", color=ACCENT, value_size=30):
    card(slide, x, y, w, h)
    accent_bar(slide, x + 0.18, y + 0.18, 0.34, 0.055, color)
    text(slide, value, x + 0.18, y + 0.31, w - 0.36, 0.55, value_size, color, True)
    text(slide, label.upper(), x + 0.18, y + 0.90, w - 0.36, 0.24, 8.2, MUTED, True)
    if sub:
        text(slide, sub, x + 0.18, y + 1.12, w - 0.36, 0.28, 8.2, MUTED)


def chip(slide, x, y, w, h, label, fill, color=WHITE, size=9):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.25
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    rich_runs(p, label, size, color, True)


def add_image(slide, path, x, y, w, h, caption=None, caption_size=8.5):
    """Fit an image inside a box, preserving aspect ratio, with a thin card behind."""
    path = Path(path)
    if not path.exists():
        card(slide, x, y, w, h, fill=RGBColor(0xF1, 0xF5, 0xF9))
        text(slide, f"Missing image: {path.name}", x + 0.2, y + h / 2 - 0.15, w - 0.4, 0.3, 10, MUTED)
        return
    card(slide, x, y, w, h, fill=WHITE, line=LINE)
    pad = 0.10
    iw, ih = Image.open(path).size
    scale = min((w - 2 * pad) / iw, (h - 2 * pad) / ih)
    nw, nh = iw * scale, ih * scale
    left = x + (w - nw) / 2
    top = y + (h - nh) / 2
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(nw), Inches(nh))
    if caption:
        text(slide, caption, x, y + h + 0.06, w, 0.26, caption_size, MUTED, italic=True)


def add_table(slide, rows, x, y, w, h, col_widths, font_size=9, header_fill=NAVY,
              row_height=None, aligns=None, highlight_rows=(), highlight_fill=ACCENT_L,
              header_size=None, bold_first_col=False):
    n_rows, n_cols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    table = shape.table
    table.horz_banding = False
    table.first_row = False
    table.first_col = False
    for j, cw in enumerate(col_widths):
        table.columns[j].width = Inches(cw)
    if row_height:
        for i in range(n_rows):
            table.rows[i].height = Inches(row_height)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.025)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = header_fill
            elif i in highlight_rows:
                cell.fill.fore_color.rgb = highlight_fill
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 else RGBColor(0xF8, 0xFA, 0xFC)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = (aligns[j] if aligns else (PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER))
            r = p.add_run()
            r.text = str(val)
            f = r.font
            f.name = FONT
            f.size = Pt(header_size or font_size)
            f.bold = (i == 0) or (bold_first_col and j == 0)
            f.color.rgb = WHITE if i == 0 else INK
    return table


def header(slide, eyebrow, title, subtitle=None, footer=True, page=None):
    accent_bar(slide, 0.55, 0.52, 0.07, 0.90, ACCENT)
    text(slide, eyebrow.upper(), 0.80, 0.42, 11.5, 0.28, 8.8, ACCENT, True)
    text(slide, title, 0.80, 0.68, 11.9, 0.72, 27, INK, True, spacing=0.95)
    if subtitle:
        text(slide, subtitle, 0.82, 1.42, 11.7, 0.40, 12.5, MUTED, spacing=1.05)
    # faint ring, top-right
    ring = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(11.9), Inches(-1.15), Inches(3.1), Inches(3.1))
    ring.fill.background()
    ring.line.color.rgb = LINE
    ring.line.width = Pt(1)
    ring.shadow.inherit = False
    if footer:
        ln = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(7.07), Inches(12.23), Inches(0.012))
        ln.fill.solid()
        ln.fill.fore_color.rgb = LINE
        ln.line.fill.background()
        ln.shadow.inherit = False
        text(slide, "SolarCell Sentinel v2  ·  Anomaly detection & review triage", 0.55, 7.14, 8.0, 0.22, 7.8, MUTED)
        if page is not None:
            text(slide, f"{page:02d} / 25", 11.55, 7.14, 1.23, 0.22, 7.8, MUTED, align=PP_ALIGN.RIGHT)


def notes(slide, value):
    slide.notes_slide.notes_text_frame.text = value


def arrow(slide, x, y, w=0.28, h=0.26):
    sh = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def numbered_circle(slide, x, y, d, label, fill, color=WHITE, size=12):
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    rich_runs(p, label, size, color, True)


prs = Presentation()
prs.slide_width = Inches(W)
prs.slide_height = Inches(H)
prs.core_properties.title = "SolarCell Sentinel v2 — Anomaly Detection for Perovskite Solar-Cell Experiments"
prs.core_properties.author = "SolarCell Sentinel project"
prs.core_properties.subject = "ML project presentation, 25 slides"


# ================================================================================================
# 1. TITLE
# ================================================================================================
s = new_slide(NAVY)
# decorative rings
for cx, cy, d, col in [(9.6, -0.8, 5.4, RGBColor(0x1A, 0x4C, 0x70)), (10.6, 0.2, 3.5, RGBColor(0x2A, 0x6F, 0x97)),
                       (11.5, 1.1, 1.7, RGBColor(0x6D, 0x5B, 0xD0))]:
    ring = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx), Inches(cy), Inches(d), Inches(d))
    ring.fill.background()
    ring.line.color.rgb = col
    ring.line.width = Pt(1.2)
    ring.shadow.inherit = False
# soft blocks
blk = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.05), Inches(4.55), Inches(3.55), Inches(0.10))
blk.adjustments[0] = 0.5
blk.fill.solid(); blk.fill.fore_color.rgb = VIOLET; blk.line.fill.background(); blk.shadow.inherit = False

text(s, "MACHINE LEARNING PROJECT  ·  2026", 0.92, 1.28, 8.0, 0.3, 10, RGBColor(0x9E, 0xD0, 0xE8), True)
text(s, "SolarCell\nSentinel", 0.88, 1.62, 7.4, 1.55, 52, WHITE, True, spacing=0.88)
accent_bar(s, 0.92, 3.38, 1.35, 0.07, ACCENT)
text(s, "Anomaly detection and review triage for perovskite solar-cell experiments",
     0.92, 3.60, 7.2, 1.15, 19, RGBColor(0xD7, 0xE3, 0xEE), spacing=1.12)
# facts
facts = [("42,443", "experiment records", 0.92), ("5", "detectors + physics rules", 3.20), ("v2.0.0", "upgraded pipeline & dashboard", 5.52)]
for val, label, fx in facts:
    text(s, val, fx, 5.28, 2.0, 0.44, 22, WHITE, True)
    text(s, label, fx, 5.77, 2.1, 0.4, 9.5, RGBColor(0x9E, 0xD0, 0xE8))
text(s, "A flag is a lead for a human to check — not a verdict.", 0.92, 6.62, 7.0, 0.3, 10, RGBColor(0x9E, 0xD0, 0xE8), italic=True)

# device stack visual
layers = [
    ("Glass / FTO", RGBColor(0x9E, 0xD0, 0xE8)),
    ("ETL", RGBColor(0x6D, 0x5B, 0xD0)),
    ("Perovskite", RGBColor(0xD1, 0x49, 0x5B)),
    ("HTL", RGBColor(0x2A, 0x6F, 0x97)),
    ("Back contact", RGBColor(0xCB, 0xD5, 0xE1)),
]
bx, bw, by = 9.15, 3.30, 1.55
for i, (label, col) in enumerate(layers):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(by + i * 0.60), Inches(bw), Inches(0.48))
    sh.adjustments[0] = 0.12
    sh.fill.solid(); sh.fill.fore_color.rgb = col; sh.line.fill.background(); sh.shadow.inherit = False
    tf = sh.text_frame
    tf.margin_left = Inches(0.14); tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    rich_runs(p, label, 10, WHITE if label != "Back contact" else INK, True)
text(s, "one row = one fabricated device", bx, 4.73, bw, 0.3, 8.5, RGBColor(0x9E, 0xD0, 0xE8), italic=True, align=PP_ALIGN.CENTER)
text(s, "DATA  →  DETECT  →  EXPLAIN  →  REVIEW", bx, 5.35, bw, 0.28, 8.2, RGBColor(0x9E, 0xD0, 0xE8), True, align=PP_ALIGN.CENTER)
notes(s, "Title slide. This is an upgrade of the original SolarCell Sentinel project: a full ML pipeline, a rebuilt dashboard, and a reproducible report. The dataset is 42,443 literature records of perovskite solar cells. The project's job is to turn a messy experiment table into a ranked, explainable review queue.")


# ================================================================================================
# 2. EXECUTIVE SUMMARY
# ================================================================================================
s = new_slide()
header(s, "At a glance", "From 42,443 messy records to 108 critical reviews",
       "What the upgraded system does, what it found, and why it is usable", page=2)
for i, (v, l, sub, col) in enumerate([
    ("42,443", "raw records", "30 literature columns", ACCENT),
    ("39,203", "scored records", "complete J–V metrics", TEAL),
    ("785", "consensus flags", "2.0 % review budget", DANGER),
    ("108", "critical reviews", "priority ≥ 75", VIOLET),
]):
    kpi(s, 0.65 + i * 3.07, 1.98, 2.86, 1.48, v, l, sub, col, 30)
cols = [
    ("What we built", ACCENT, [
        "Five unsupervised detectors + graded physics rules",
        "Consensus score and a transparent 0–100 priority",
        "Saved scoring bundle and SQLite review log",
    ]),
    ("What we found", DANGER, [
        "**32.6 %** of flags break a physics rule",
        "**214** dead devices, **313** rare-but-plausible cells",
        "**29** potential over-performers for follow-up",
    ]),
    ("Why it matters", TEAL, [
        "Review starts at the most defensible records",
        "Every flag has a reason and per-record drivers",
        "New experiments can be scored without retraining",
    ]),
]
for i, (title, col, items) in enumerate(cols):
    x = 0.65 + i * 4.09
    card(s, x, 3.72, 3.84, 2.72)
    accent_bar(s, x + 0.22, 3.94, 0.36, 0.06, col)
    text(s, title, x + 0.22, 4.10, 3.4, 0.3, 12.5, INK, True)
    bullets(s, items, x + 0.22, 4.53, 3.4, 1.72, 10.4, INK, col, gap=7)
text(s, "The key shift in v2: the output is not a score — it is a review decision with evidence.",
     0.65, 6.67, 12.0, 0.28, 10.5, MUTED, italic=True)
notes(s, "Executive summary. The four numbers to remember are 42,443 raw records, 39,203 scored records, 785 consensus flags at a 2% budget, and 108 critical reviews. Version 2 is about trust and workflow: five detectors, physics rules, explicit priority, explanations, and a bundle that scores new data.")


# ================================================================================================
# 3. PROBLEM
# ================================================================================================
s = new_slide()
header(s, "The problem", "Experiment tables hide errors, dead cells and rare wins",
       "Manual review does not scale; a single anomaly score is not enough", page=3)
bullets(s, [
    "**Literature-scale data.** Tens of thousands of devices, described inconsistently across papers.",
    "**Missing and mixed-format values.** Thickness, anneal settings and fill factor arrive as text or mixed units.",
    "**No ground-truth labels.** Nobody has marked which historical records are wrong.",
    "**Different kinds of unusual.** A typo, a dead cell and a record-breaking result all look like outliers.",
    "**A score is not a decision.** A reviewer needs the reason, the evidence, and what to check first.",
], 0.70, 2.05, 6.45, 4.3, 13.6, INK, ACCENT, gap=12)
# right cards
steps = [
    ("1", "Is it wrong?", "Separate physics violations from rare-but-valid experiments.", DANGER),
    ("2", "Why is it unusual?", "Show the measurements and process choices that drive the score.", ACCENT),
    ("3", "What should I review first?", "Rank by evidence quality, not by raw anomaly score alone.", VIOLET),
]
for i, (n, title, body, col) in enumerate(steps):
    y = 2.02 + i * 1.36
    card(s, 7.45, y, 5.25, 1.16)
    numbered_circle(s, 7.65, y + 0.28, 0.56, n, col, size=15)
    text(s, title, 8.40, y + 0.18, 4.1, 0.3, 13, INK, True)
    text(s, body, 8.40, y + 0.53, 4.08, 0.5, 9.8, MUTED)
card(s, 7.45, 6.14, 5.25, 0.58, fill=NAVY, line=None)
text(s, "A flag is a lead for a human to check — not a verdict.",
     7.65, 6.28, 4.9, 0.3, 10.5, WHITE, italic=True)
notes(s, "The problem is not just detecting outliers. The same statistical signal can mean a typo, a dead device, or a genuinely interesting result. And with no labels, the project has to be honest about what it can and cannot prove. That motivates the taxonomy, the explanations and the review priority.")


# ================================================================================================
# 4. DATASET
# ================================================================================================
s = new_slide()
header(s, "Data", "A literature-scale perovskite device table",
       "One row is one fabricated device, from stack and process to measured J–V performance", page=4)
for i, (v, l, sub, col) in enumerate([
    ("42,443", "records", "rows × 30 columns", ACCENT),
    ("7", "composition families", "MA, FA, mixed, inorganic, tin…", VIOLET),
    ("4", "J–V metrics", "Voc · Jsc · FF · PCE", TEAL),
    ("39,152", "nip + pin cells", "27,386 nip · 11,766 pin", AMBER),
]):
    kpi(s, 0.65 + i * 3.07, 1.96, 2.86, 1.40, v, l, sub, col, 27)
text(s, "What each record describes", 0.70, 3.62, 5.1, 0.3, 12, INK, True)
bullets(s, [
    "**Device stack:** substrate, ETL, perovskite, HTL, back contact, encapsulation",
    "**Absorber:** A/B/C ions, short-form composition, additives, thickness",
    "**Process:** deposition route, solvents, steps, quenching, anneal temperature/time",
    "**Performance:** Voc (V), Jsc (mA/cm²), FF, PCE (%)",
], 0.70, 4.00, 5.15, 2.2, 11.2, INK, ACCENT, gap=7)
add_image(s, COMP_CHART, 6.15, 3.55, 6.55, 3.10, "Composition family counts after cleaning (39,203 scorable records).", 8.3)
text(s, "Tin-based and Sn–Pb families are small but chemically distinctive — a recurring theme in the results.",
     0.70, 6.55, 12.0, 0.28, 9.2, MUTED, italic=True)
notes(s, "The dataset is a literature table, not a sensor stream. Each row combines a device stack, absorber chemistry, process conditions and four J–V metrics. Composition families are derived from the short-form composition. Notice the class imbalance: MA-based devices dominate, while tin and Sn–Pb families are small, which matters when interpreting enrichment.")


# ================================================================================================
# 5. DATA QUALITY
# ================================================================================================
s = new_slide()
header(s, "Data quality", "Missingness is structural, not random",
       "The table is rich but incomplete; missingness itself carries information", page=5)
add_image(s, FIG / "01_missing_values.png", 0.65, 2.02, 7.25, 3.95,
          "Share of missing values per raw column.", 8.3)
stats = [
    ("69 %", "perovskite thickness missing", DANGER),
    ("88 %", "additive concentration missing", VIOLET),
    ("823", "J–V curves not measured", ACCENT),
    ("2.9 %", "rows complete on every column", TEAL),
]
for i, (v, l, col) in enumerate(stats):
    y = 2.02 + i * 0.95
    card(s, 8.15, y, 4.55, 0.80)
    text(s, v, 8.32, y + 0.10, 1.30, 0.36, 20, col, True)
    text(s, l, 9.62, y + 0.20, 2.92, 0.36, 9.5, INK)
card(s, 8.15, 5.92, 4.55, 0.82, fill=AMBER_L, line=RGBColor(0xF2, 0xD7, 0x9A))
text(s, "Do not impute your way out of the problem.", 8.34, 6.07, 4.2, 0.26, 10.4, INK, True)
text(s, "Missing process metadata is a real signal about reporting quality.",
     8.34, 6.33, 4.2, 0.26, 8.8, MUTED)
notes(s, "Missingness is concentrated in a few columns: perovskite thickness, additive concentration and additives. Only about 3% of raw rows are complete on every column. We do not fabricate values in the results table; models use median filling with missing indicators, and missingness is exposed as a process-quality signal.")


# ================================================================================================
# 6. CLEANING
# ================================================================================================
s = new_slide()
header(s, "Preprocessing", "Cleaning is documented, reversible and auditable",
       "Every rule writes an audit entry — no silent row drops", page=6)
flow = [
    ("42,443", "raw rows", ACCENT),
    ("41,079", "after de-duplication", VIOLET),
    ("39,203", "scorable records", TEAL),
]
for i, (v, l, col) in enumerate(flow):
    x = 0.65 + i * 4.10
    card(s, x, 1.98, 3.55, 1.02)
    text(s, v, x + 0.20, 2.10, 1.55, 0.4, 22, col, True)
    text(s, l, x + 1.72, 2.22, 1.65, 0.32, 9.8, MUTED)
    if i < 2:
        arrow(s, x + 3.66, 2.34, 0.28, 0.26)
text(s, "1,364 exact duplicates removed", 0.65, 3.12, 3.6, 0.24, 8.8, MUTED)
text(s, "1,876 unscorable rows kept, labelled", 4.75, 3.12, 3.6, 0.24, 8.8, MUTED)
rows = [
    ["Decision", "Treatment", "Reason"],
    ["Duplicates", "First occurrence kept; 1,364 exact repeats removed", "Repeated rows distort density and rarity"],
    ["Text → numbers", "Parse thickness, anneal temp/time, back-contact thickness", "Makes process settings model-ready"],
    ["Fill factor scale", "20 percentage values divided by 100", "Mixed units in one fraction column"],
    ["Missing metrics", "116 values recovered from PCE = Voc × Jsc × FF", "Recover only physically plausible identities"],
    ["Categorical missing", "Replace with 'Unknown' + missing indicators", "'Unknown' is informative; keep the row"],
    ["Out-of-range electrical", "Keep and flag by rules; never delete", "The impossible value is the target"],
]
add_table(s, rows, 0.65, 3.55, 12.03, 3.05, [1.55, 4.55, 5.93], 9.2, row_height=0.40)
notes(s, "Cleaning is deliberately conservative. Duplicates are removed, text-encoded process values are parsed, a few fill factors are rescaled, and missing electrical metrics are recovered only when the PCE identity is plausible. Out-of-range electrical values are never deleted — they are exactly what the review workflow should surface.")


# ================================================================================================
# 7. FEATURES
# ================================================================================================
s = new_slide()
header(s, "Feature engineering", "Teach the model the physics, not just the columns",
       "The consistency term turns four measurements into a self-check", page=7)
card(s, 0.65, 1.98, 6.15, 3.28, fill=WHITE)
text(s, "ELECTRICAL VIEW  ·  5 FEATURES", 0.90, 2.18, 4.5, 0.26, 8.5, ACCENT, True)
text(s, "PCE_calc = Voc × Jsc × FF", 0.90, 2.58, 5.7, 0.48, 22, INK, True)
text(s, "log_consistency = ln(PCE_calc / PCE)", 0.90, 3.16, 5.7, 0.44, 18, VIOLET, True)
text(s, "For a self-consistent record this is ≈ 0. Large positive or negative values reveal\nreporting, unit or transcription errors — even when every single value looks plausible.",
     0.90, 3.78, 5.55, 0.85, 10.2, MUTED, spacing=1.18)
text(s, "Also: robust scaling, so extreme values do not dominate.", 0.90, 4.80, 5.5, 0.28, 9.0, MUTED, italic=True)
card(s, 0.65, 5.45, 6.15, 1.05, fill=ACCENT_L, line=RGBColor(0xBF, 0xD7, 0xE6))
text(s, "Ablation proof", 0.88, 5.60, 1.5, 0.26, 9.4, ACCENT, True)
text(s, "Average precision falls from **0.50** to **0.14** when log_consistency is removed.",
     2.20, 5.59, 4.35, 0.55, 10.5, INK)
# process groups
groups = [
    ("Absorber", ["A / B / C ions", "short-form composition", "additives", "thickness"], VIOLET),
    ("Deposition", ["procedure", "solvents", "number of steps", "quenching"], ACCENT),
    ("Stack", ["ETL", "HTL", "back contact", "architecture"], TEAL),
    ("Conditions", ["anneal temperature", "anneal time", "encapsulation", "layer count"], AMBER),
]
for i, (title, items, col) in enumerate(groups):
    x = 7.05 + (i % 2) * 2.87
    y = 1.98 + (i // 2) * 2.26
    card(s, x, y, 2.68, 2.05)
    accent_bar(s, x + 0.18, y + 0.18, 0.30, 0.055, col)
    text(s, title, x + 0.18, y + 0.32, 2.3, 0.28, 11.5, INK, True)
    bullets(s, items, x + 0.18, y + 0.72, 2.30, 1.2, 9.0, MUTED, col, gap=2.5, bullet="·  ")
text(s, "Process features are frequency-encoded; rare combinations become visible without hand-labelling.",
     7.05, 6.52, 5.6, 0.28, 8.8, MUTED, italic=True)
notes(s, "The key feature is log_consistency: the log ratio of the PCE implied by Voc, Jsc and FF to the reported PCE. For a valid record it is near zero. The ablation proves it matters: average precision drops from about 0.50 to 0.14 without it. The process side covers absorber chemistry, deposition, stack and conditions.")


# ================================================================================================
# 8. RULES
# ================================================================================================
s = new_slide()
header(s, "Physics rules", "Rules catch what statistics can miss",
       "Independent, interpretable checks — and a graded severity, not just yes/no", page=8)
rows = [
    ["Rule", "Threshold", "Records"],
    ["PCE above Shockley–Queisser", "PCE > 33.7 %", f"{RULES['rule_pce_above_sq_limit']}"],
    ["Implausible open-circuit voltage", "Voc > 1.7 V or < 0", f"{RULES['rule_voc_implausible']}"],
    ["Implausible current density", "Jsc > 35 mA/cm² or < 0", f"{RULES['rule_jsc_implausible']}"],
    ["Fill factor out of range", "FF outside 0–1", f"{RULES['rule_ff_out_of_range']}"],
    ["PCE identity mismatch", "|Voc·Jsc·FF / PCE − 1| > 20 %", f"{RULES['rule_inconsistent_pce']}"],
    ["Any rule", "at least one violation", f"{RULES['rule_any']:,}"],
]
add_table(s, rows, 0.65, 2.00, 7.65, 3.45, [2.80, 3.10, 1.35], 9.6, row_height=0.37,
          highlight_rows=(6,), highlight_fill=DANGER_L)
for i, (v, l, sub, col) in enumerate([
    ("1,015", "rule violations", "32.6 % of consensus flags", DANGER),
    ("11", "hard physical violations", "impossible PCE / Voc / Jsc", VIOLET),
    ("0.74", "mean severity, rule-positive", "graded 0–1, used in priority", TEAL),
]):
    y = 2.00 + i * 1.22
    card(s, 8.55, y, 4.15, 1.05)
    text(s, v, 8.75, y + 0.13, 1.45, 0.38, 21, col, True)
    text(s, l, 10.10, y + 0.15, 2.4, 0.27, 9.6, INK, True)
    text(s, sub, 10.10, y + 0.45, 2.4, 0.26, 8.4, MUTED)
card(s, 0.65, 5.82, 12.03, 0.72, fill=AMBER_L, line=RGBColor(0xF2, 0xD7, 0x9A))
text(s, "Rules are weak labels, not truth.", 0.88, 5.97, 2.6, 0.26, 10.5, INK, True)
text(s, "A violation is a lead; a rule-clean record can still be wrong. But with no ground truth, rules are the only external check we have.",
     3.20, 5.96, 9.15, 0.38, 9.6, MUTED)
notes(s, "The rule engine is independent of the models. It checks the single-junction efficiency limit, voltage and current plausibility, fill-factor range, and the PCE identity. It finds 1,015 violations, but only 11 are hard physical impossibilities; most are milder consistency mismatches. The severity score grades the distance and feeds the priority.")


# ================================================================================================
# 9. TAXONOMY
# ================================================================================================
s = new_slide()
header(s, "Anomaly taxonomy", "Not every anomaly is a defect",
       "Every scored record gets a context-aware label; 38,388 remain Normal", page=9)
labels = [
    ("Suspect measurement", TYPES.get("Suspect measurement", 0), DANGER,
     "Flagged and a physics or consistency rule is violated.", "Verify against the paper first."),
    ("Low / non-functional", TYPES.get("Low / non-functional", 0), VIOLET,
     "Flagged with PCE below 1 %.", "Dead device or failed experiment."),
    ("Unusual combination", TYPES.get("Unusual combination", 0), TEAL,
     "Flagged, plausible values, PCE ≥ 1 %.", "Rare but valid behaviour."),
    ("Outstanding performer", TYPES.get("Outstanding performer", 0), AMBER,
     "PCE far above expectation, consistent, no rule broken.", "Candidate for a closer look."),
]
for i, (name, count, col, definition, action) in enumerate(labels):
    x = 0.65 + i * 3.07
    card(s, x, 2.00, 2.86, 3.22)
    rect = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.00), Inches(2.86), Inches(0.10))
    rect.adjustments[0] = 0.5
    rect.fill.solid(); rect.fill.fore_color.rgb = col; rect.line.fill.background(); rect.shadow.inherit = False
    text(s, str(count), x + 0.22, 2.28, 2.4, 0.60, 30, col, True)
    text(s, name, x + 0.22, 3.02, 2.45, 0.30, 12.2, INK, True)
    text(s, definition, x + 0.22, 3.45, 2.42, 0.92, 9.4, MUTED, spacing=1.12)
    text(s, action, x + 0.22, 4.52, 2.42, 0.50, 8.8, col, True, italic=True)
# stacked distribution bar
card(s, 0.65, 5.55, 12.03, 0.78, fill=WHITE)
text(s, "38,388 Normal", 0.88, 5.75, 2.2, 0.26, 9.3, MUTED, True)
text(s, "815 records worth a look  (2.1 %)", 10.0, 5.75, 2.45, 0.26, 9.0, INK, True, align=PP_ALIGN.RIGHT)
track_x, track_w = 2.95, 6.75
for x, w, col in [(track_x, track_w * 0.96, RGBColor(0xE2, 0xE8, 0xF0)),
                  ]:
    rect = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(5.82), Inches(w), Inches(0.16))
    rect.adjustments[0] = 0.5
    rect.fill.solid(); rect.fill.fore_color.rgb = col; rect.line.fill.background(); rect.shadow.inherit = False
seg = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(track_x + track_w * 0.96), Inches(5.82), Inches(track_w * 0.04), Inches(0.16))
seg.adjustments[0] = 0.5
seg.fill.solid(); seg.fill.fore_color.rgb = DANGER; seg.line.fill.background(); seg.shadow.inherit = False
text(s, "The type explains context. It does not prove a defect, and it does not replace the review decision.",
     0.65, 6.57, 12.0, 0.28, 9.2, MUTED, italic=True)
notes(s, "The taxonomy separates four kinds of unusual. Suspect measurement means a rule is broken. Low/non-functional means the device is effectively dead. Unusual combination is rare but plausible. Outstanding performer is a residual-driven opportunity. 38,388 records remain Normal. The label is context, not a verdict.")


# ================================================================================================
# 10. ARCHITECTURE
# ================================================================================================
s = new_slide()
header(s, "System", "One pipeline, from CSV to review decision",
       "The same code path powers the batch run, the dashboard and live scoring", page=10)
steps = [
    ("01", "Ingest", "CSV + schema\nchecks", ACCENT),
    ("02", "Clean & derive", "parse, audit,\nfeatures", TEAL),
    ("03", "Rules", "graded physics\nchecks", DANGER),
    ("04", "Detect", "5 detectors +\nprocess model", VIOLET),
    ("05", "Consensus", "priority 0–100\n+ bands", AMBER),
    ("06", "Explain & review", "reasons, drivers,\nnearest neighbours", ACCENT),
]
for i, (n, title, body, col) in enumerate(steps):
    x = 0.66 + i * 1.98
    card(s, x, 2.02, 1.80, 1.42)
    text(s, n, x + 0.14, 2.14, 0.45, 0.25, 8.2, col, True)
    text(s, title, x + 0.14, 2.43, 1.52, 0.28, 10.8, INK, True)
    text(s, body, x + 0.14, 2.77, 1.52, 0.55, 8.3, MUTED, spacing=1.12)
    if i < 5:
        arrow(s, x + 1.82, 2.60, 0.14, 0.22)
# outputs
outs = [
    ("Results", "anomaly_results.csv · review_queue.csv · 14 figures · DOCX report", ACCENT),
    ("Reusable bundle", "sentinel_bundle.joblib · scalers, detectors, thresholds, PCE model", VIOLET),
    ("Review loop", "reviews.sqlite + Streamlit decision form, keyed by dataset + row", TEAL),
]
for i, (title, body, col) in enumerate(outs):
    x = 0.66 + i * 4.10
    card(s, x, 3.78, 3.86, 1.20)
    accent_bar(s, x + 0.20, 3.96, 0.30, 0.06, col)
    text(s, title, x + 0.20, 4.10, 3.4, 0.28, 11.2, INK, True)
    text(s, body, x + 0.20, 4.45, 3.42, 0.42, 8.4, MUTED)
# bottom run strip
card(s, 0.66, 5.35, 12.02, 1.22, fill=NAVY, line=None)
text(s, "RUN", 0.92, 5.53, 0.6, 0.25, 8.2, RGBColor(0x9E, 0xD0, 0xE8), True)
text(s, "python run_pipeline.py", 1.55, 5.48, 3.4, 0.30, 12.0, WHITE, True, font="Consolas")
text(s, "streamlit run app.py", 5.45, 5.48, 3.0, 0.30, 12.0, WHITE, True, font="Consolas")
text(s, "python build_report.py", 8.85, 5.48, 3.2, 0.30, 12.0, WHITE, True, font="Consolas")
text(s, "~1 minute · one CPU · deterministic seed", 0.92, 5.92, 8.0, 0.24, 8.5, RGBColor(0x9E, 0xD0, 0xE8))
notes(s, "This is the full system. The batch pipeline and the dashboard share the same cleaning, feature and scoring code. The outputs are not just charts: there is a ranked queue, a reusable joblib bundle, and a SQLite review log. That is what makes the project operationally useful beyond this dataset.")


# ================================================================================================
# 11. DETECTORS I
# ================================================================================================
s = new_slide()
header(s, "Detection models · 1/2", "Three ways to be unusual",
       "Global isolation, local density and a learned boundary", page=11)
models = [
    ("IF", "Isolation Forest", "Isolates a record with a few random splits.",
     ["400 trees · electrical features", "Score = − mean path depth", "Best weak-label ROC AUC: 0.96"], ACCENT),
    ("LOF", "Local Outlier Factor", "Compares a record's density with its 35 nearest neighbours.",
     ["Novelty mode scores new rows", "Finds locally sparse pockets", "Weak-label AP: 0.08"], VIOLET),
    ("SVM", "One-Class SVM", "Learns a boundary around the normal cloud.",
     ["RBF kernel; 6,000-row fit sample", "Sensitive to the boundary shape", "Weak-label AP: 0.22"], TEAL),
]
for i, (abbr, name, desc, pts, col) in enumerate(models):
    x = 0.65 + i * 3.99
    card(s, x, 2.00, 3.76, 3.92)
    numbered_circle(s, x + 0.24, 2.22, 0.58, abbr, col, size=14)
    text(s, name, x + 0.96, 2.30, 2.6, 0.31, 14, INK, True)
    text(s, desc, x + 0.24, 3.00, 3.22, 0.74, 9.8, MUTED, spacing=1.14)
    bullets(s, pts, x + 0.24, 3.90, 3.20, 1.55, 9.0, INK, col, gap=5, bullet="·  ")
text(s, "All three return a score; the pipeline converts every score to a percentile rank before comparison.",
     0.65, 6.38, 12.02, 0.28, 9.4, MUTED, italic=True)
notes(s, "The first three detectors answer different questions. Isolation Forest asks how quickly a point is isolated; LOF asks whether it is locally sparse; One-Class SVM asks whether it falls outside a learned boundary. They share the five electrical features and use novelty mode so they can score new files.")


# ================================================================================================
# 12. DETECTORS II
# ================================================================================================
s = new_slide()
header(s, "Detection models · 2/2", "Two global views and one process view",
       "Reconstruction error, covariance shape, and rare material/manufacturing combinations", page=12)
models = [
    ("AE", "Autoencoder", "Compresses the 5-D electrical vector to 3-D and reconstructs it.",
     ["5-8-3-8-5 scikit-learn MLP", "Score = reconstruction MSE", "Weak-label AP: 0.24"], VIOLET),
    ("RC", "Robust covariance", "Models the global elliptical shape of normal records.",
     ["Minimum-covariance determinant fit", "Complements Isolation Forest", "Overlap J = 0.48 with IF"], ACCENT),
    ("PIF", "Process-combination IF", "Scores the rarity of the material and process recipe.",
     ["Frequency-encoded categoricals", "Numeric process settings", "Independent of performance"], TEAL),
]
for i, (abbr, name, desc, pts, col) in enumerate(models):
    x = 0.65 + i * 3.99
    card(s, x, 2.00, 3.76, 3.92)
    numbered_circle(s, x + 0.24, 2.22, 0.58, abbr, col, size=12)
    text(s, name, x + 0.96, 2.30, 2.6, 0.31, 14, INK, True)
    text(s, desc, x + 0.24, 3.00, 3.22, 0.74, 9.8, MUTED, spacing=1.14)
    bullets(s, pts, x + 0.24, 3.90, 3.20, 1.55, 9.0, INK, col, gap=5, bullet="·  ")
# bottom callout
card(s, 0.65, 6.10, 5.85, 0.66, fill=ACCENT_L, line=RGBColor(0xBF, 0xD7, 0xE6))
text(s, "Agreement is evidence; disagreement is information.", 0.86, 6.27, 5.4, 0.28, 10.4, ACCENT, True)
card(s, 6.68, 6.10, 5.99, 0.66, fill=WHITE)
text(s, "785 flags   ·   917 flagged by ≥2   ·   28 by all 5", 6.88, 6.27, 5.6, 0.28, 10.4, INK, True)
notes(s, "The second group adds diversity. The autoencoder looks at reconstruction error. Robust covariance gives a global elliptical view and is especially good on hard violations. The process-combination model ignores performance entirely and asks whether the recipe itself is rare. This diversity is the point of the consensus.")


# ================================================================================================
# 13. CONSENSUS
# ================================================================================================
s = new_slide()
header(s, "Consensus", "Five opinions, one review budget",
       "Rank each detector, average the ranks, flag the top 2 % — no single model decides", page=13)
steps = [
    ("1", "Percentile rank", "Convert each detector score to 0–100."),
    ("2", "Average the ranks", "Use all available detectors; dynamic in fast mode."),
    ("3", "Apply the budget", "Flag the top 2 % by consensus score."),
]
for i, (n, title, body) in enumerate(steps):
    y = 2.00 + i * 1.02
    numbered_circle(s, 0.68, y + 0.06, 0.48, n, ACCENT, size=13)
    text(s, title, 1.30, y, 4.3, 0.28, 11.6, INK, True)
    text(s, body, 1.30, y + 0.32, 4.4, 0.26, 9.2, MUTED)
card(s, 0.65, 5.02, 5.60, 1.28, fill=NAVY, line=None)
text(s, "785", 0.90, 5.35, 1.50, 0.58, 30, WHITE, True)
text(s, "consensus flags", 2.38, 5.42, 2.4, 0.28, 11.0, RGBColor(0x9E, 0xD0, 0xE8), True)
text(s, "2.0 % review budget  ·  threshold 92.84", 2.38, 5.76, 3.5, 0.26, 9.0, RGBColor(0xD7, 0xE3, 0xEE))
bullets(s, [
    "**917** records flagged by at least two detectors",
    "**28** records flagged by all five",
    "Pairwise Jaccard overlap: **0.04–0.48**",
], 0.68, 6.42, 5.5, 0.55, 8.8, INK, ACCENT, gap=1, bullet="·  ")
add_image(s, FIG / "06_model_agreement.png", 6.48, 2.00, 5.95, 4.30,
          "Jaccard overlap between flagged sets. Isolation Forest and robust covariance overlap most; LOF is the most independent.",
          8.0)
notes(s, "Consensus is simple and auditable. Each detector score becomes a percentile rank; we average the available ranks; the top 2% becomes the consensus flag. The matrix shows the detectors are not redundant: overlap ranges from 0.04 to 0.48. 917 records are corroborated by at least two detectors, but only 28 by all five.")


# ================================================================================================
# 14. PRIORITY
# ================================================================================================
s = new_slide()
header(s, "Triage", "Priority is a workflow, not a second anomaly score",
       "Six explicit signals combine into a 0–100 review priority", page=14)
weights = [
    ("Consensus rank", 30, ACCENT),
    ("Rule severity", 25, DANGER),
    ("Detector agreement", 15, VIOLET),
    ("PCE residual extremity", 12, TEAL),
    ("Process rarity", 10, AMBER),
    ("Categorical rarity", 8, SLATE),
]
text(s, "WEIGHTS", 0.68, 1.98, 2.0, 0.26, 8.4, MUTED, True)
for i, (label, weight, col) in enumerate(weights):
    y = 2.38 + i * 0.62
    text(s, label, 0.68, y, 2.05, 0.26, 9.4, INK, True)
    track = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(2.78), Inches(y + 0.05), Inches(3.10), Inches(0.15))
    track.adjustments[0] = 0.5
    track.fill.solid(); track.fill.fore_color.rgb = RGBColor(0xE8, 0xEE, 0xF5); track.line.fill.background(); track.shadow.inherit = False
    fill = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(2.78), Inches(y + 0.05), Inches(3.10 * weight / 30.0), Inches(0.15))
    fill.adjustments[0] = 0.5
    fill.fill.solid(); fill.fill.fore_color.rgb = col; fill.line.fill.background(); fill.shadow.inherit = False
    text(s, f"{weight}%", 5.98, y, 0.62, 0.26, 9.4, col, True, align=PP_ALIGN.RIGHT)
text(s, "Explicit policy: change the weights, not the model.", 0.68, 6.28, 5.8, 0.28, 9.2, MUTED, italic=True)
# bands
text(s, "PRIORITY BANDS", 6.95, 1.98, 2.6, 0.26, 8.4, MUTED, True)
bands = [
    ("Critical", BANDS["Critical"], "≥ 75", DANGER, DANGER_L, "Work first"),
    ("High", BANDS["High"], "55–74", VIOLET, VIOLET_L, "Same week"),
    ("Medium", BANDS["Medium"], "35–54", AMBER, AMBER_L, "Batch review"),
    ("Low", BANDS["Low"], "< 35", TEAL, TEAL_L, "Archive / sample"),
]
for i, (name, count, thresh, col, light, action) in enumerate(bands):
    y = 2.38 + i * 0.92
    card(s, 6.95, y, 5.72, 0.80, fill=light, line=col)
    text(s, name, 7.15, y + 0.14, 1.65, 0.30, 11.5, col, True)
    text(s, f"{count:,}", 8.92, y + 0.08, 1.45, 0.42, 19, INK, True)
    text(s, thresh, 10.55, y + 0.18, 0.72, 0.26, 9.0, MUTED, True)
    text(s, action, 11.35, y + 0.18, 1.15, 0.26, 8.4, MUTED)
card(s, 6.95, 6.18, 5.72, 0.54, fill=WHITE)
text(s, "25 Critical records are rule-positive but outside the 2 % consensus budget.",
     7.12, 6.31, 5.4, 0.26, 8.6, MUTED)
notes(s, "Priority is deliberately not another anomaly score. It combines six explicit signals, and the weights can be changed without retraining. The bands turn the score into a workflow: 108 Critical, 564 High, 4,978 Medium and 33,553 Low. Note that 25 Critical records are rule-positive but fall outside the 2% consensus budget; that is the priority doing its job by surfacing strong rule evidence.")


# ================================================================================================
# 15. PCE BASELINE
# ================================================================================================
s = new_slide()
header(s, "Expectation model", "What should this recipe have produced?",
       "A materials/process-only PCE model separates genuine over-performers from unusual recipes", page=15)
rows = [
    ["Model", "Out-of-fold R²", "MAE (pp)"],
    ["Random Forest", f"{RF.get('r2_oof', 0):.3f}", f"{RF.get('mae_oof', 0):.2f}"],
    ["HistGradientBoosting", f"{HGB.get('r2_oof', 0):.3f}", f"{HGB.get('mae_oof', 0):.2f}"],
]
add_table(s, rows, 0.65, 1.98, 5.55, 1.42, [2.20, 1.60, 1.20], 10.2, row_height=0.42, highlight_rows=(1,), highlight_fill=ACCENT_L)
text(s, "Random Forest retained: higher R², lower error.", 0.65, 3.48, 5.5, 0.26, 9.2, ACCENT, True)
text(s, "TOP MATERIAL / PROCESS DRIVERS", 0.68, 3.92, 4.6, 0.26, 8.2, MUTED, True)
drivers = [("Quenching", 11.3), ("Deposition solvents", 8.4), ("B-site ions", 8.0),
           ("Composition short form", 7.0), ("A-site ions", 6.4), ("HTL stack", 6.2)]
for i, (label, pct) in enumerate(drivers):
    y = 4.28 + i * 0.35
    text(s, label, 0.70, y, 2.05, 0.22, 8.4, INK)
    track = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(2.82), Inches(y + 0.045), Inches(2.35), Inches(0.12))
    track.adjustments[0] = 0.5
    track.fill.solid(); track.fill.fore_color.rgb = RGBColor(0xE8, 0xEE, 0xF5); track.line.fill.background(); track.shadow.inherit = False
    fill = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(2.82), Inches(y + 0.045), Inches(2.35 * pct / 11.3), Inches(0.12))
    fill.adjustments[0] = 0.5
    fill.fill.solid(); fill.fill.fore_color.rgb = ACCENT; fill.line.fill.background(); fill.shadow.inherit = False
    text(s, f"{pct:.1f}%", 5.25, y, 0.60, 0.22, 8.2, MUTED, align=PP_ALIGN.RIGHT)
add_image(s, FIG / "09_rf_residuals.png", 6.45, 1.98, 6.18, 3.00,
          "Expected vs reported PCE (left) and out-of-fold residuals (right).", 8.0)
card(s, 6.45, 5.18, 6.18, 1.20, fill=AMBER_L, line=RGBColor(0xF2, 0xD7, 0x9A))
text(s, f"{RR['n']} records with |z| > 3.5", 6.68, 5.32, 3.3, 0.30, 11.0, INK, True)
text(s, f"{RR['overperform']} over-perform  ·  {RR['underperform']} under-perform  ·  {RR['also_iforest']} also in consensus flags",
     6.68, 5.70, 5.7, 0.26, 9.0, MUTED)
text(s, f"{len(OUTP)} cells remain as outstanding performers: {OUTP['PCE'].mean():.1f} % reported vs {OUTP['pce_expected'].mean():.1f} % expected.",
     6.68, 6.02, 5.7, 0.26, 9.0, AMBER, True)
text(s, "Electrical metrics are never inputs to the expectation model.", 6.45, 6.55, 6.2, 0.26, 8.8, MUTED, italic=True)
notes(s, "The expectation model uses only materials and process, never the measured electrical metrics. Random Forest beats HistGradientBoosting on identical folds, so it is retained. 726 records have extreme residuals. After excluding consensus flags and rule violations, 29 cells remain as outstanding performers: they average 18.5% PCE against 7.3% expected.")


# ================================================================================================
# 16. VALIDATION STRATEGY
# ================================================================================================
s = new_slide()
header(s, "Validation", "No labels? Validate from five angles",
       "No single check proves accuracy; together they expose instability and self-deception", page=16)
checks = [
    ("01", "Physics rules", "Weak labels", f"{RULES['rule_any']:,} violations; 11 hard limits", DANGER),
    ("02", "Detector agreement", "Corroboration", f"Jaccard {min(J[a][b] for a in J for b in J if a < b):.2f}–{max(J[a][b] for a in J for b in J if a < b):.2f}", ACCENT),
    ("03", "Seed stability", "Reproducibility", f"Mean Jaccard {STAB['mean']:.2f} over 4 seeds", VIOLET),
    ("04", "Feature ablation", "Does physics matter?", f"AP {ABL['full (5 features)']['average_precision']:.2f} → {ABL['physics-blind (4 features)']['average_precision']:.2f} without consistency", TEAL),
    ("05", "Budget sensitivity", "Policy robustness", "0.5 % → 10 % review budgets", AMBER),
]
for i, (n, title, what, result, col) in enumerate(checks):
    x = 0.65 + i * 2.40
    card(s, x, 2.00, 2.22, 3.55)
    text(s, n, x + 0.18, 2.16, 0.5, 0.26, 8.0, col, True)
    text(s, title, x + 0.18, 2.45, 1.90, 0.52, 11.2, INK, True, spacing=1.0)
    text(s, what.upper(), x + 0.18, 3.06, 1.90, 0.24, 7.6, MUTED, True)
    text(s, result, x + 0.18, 3.40, 1.88, 1.55, 8.8, INK, spacing=1.18)
    accent_bar(s, x + 0.18, 5.10, 0.34, 0.055, col)
text(s, "These checks cannot prove accuracy. They can prove that a detector is unstable, redundant, or not using the physics it claims to use.",
     0.68, 6.10, 12.0, 0.55, 11.2, MUTED, italic=True, spacing=1.1)
notes(s, "There are no ground-truth labels, so validation is indirect and multi-angle. We use physics rules as weak labels, pairwise detector agreement, seed stability, an ablation that removes the consistency feature, and sensitivity to the review budget. The point is not to claim precision; it is to make the model's behaviour inspectable.")


# ================================================================================================
# 17. DETECTOR METRICS
# ================================================================================================
s = new_slide()
header(s, "Validation · results", "Isolation Forest leads; consensus buys coverage",
       "Metrics against rule-based weak labels at the 2 % review budget", page=17)
rows = [["Detector", "Avg precision", "ROC AUC", "Precision @ budget", "Recall @ budget", "Lift"]]
for r in DM.itertuples():
    rows.append([r.detector, f"{r.average_precision:.2f}", f"{r.roc_auc:.2f}",
                 f"{r.precision_at_budget:.2f}", f"{r.recall_at_budget:.2f}", f"{r.lift_at_budget:.1f}×"])
add_table(s, rows, 0.65, 1.98, 12.03, 3.10, [2.30, 1.85, 1.55, 2.25, 2.05, 1.25], 10.0,
          row_height=0.38, highlight_rows=(1, 6), highlight_fill=ACCENT_L, bold_first_col=True)
cards = [
    ("Isolation Forest", "Best ranking quality", "AP 0.51 · ROC 0.96 · 20× lift", ACCENT),
    ("Consensus (5)", "Best corroboration", "917 flags by ≥2 · 28 by all 5", VIOLET),
    ("Weak labels", "A floor, not truth", "Rule violations are noisy proxies", AMBER),
]
for i, (title, sub, body, col) in enumerate(cards):
    x = 0.65 + i * 4.10
    card(s, x, 5.40, 3.84, 1.18)
    accent_bar(s, x + 0.20, 5.59, 0.32, 0.055, col)
    text(s, title, x + 0.20, 5.72, 3.3, 0.27, 10.8, INK, True)
    text(s, sub, x + 0.20, 6.00, 3.3, 0.24, 8.6, col, True)
    text(s, body, x + 0.20, 6.24, 3.35, 0.24, 8.3, MUTED)
notes(s, "Against weak labels, Isolation Forest is the strongest single detector: average precision 0.51, ROC AUC 0.96 and a 20x lift. The consensus is not the top scorer on this proxy, but it is corroborated and more stable. That is the right trade-off for a review queue, where evidence quality matters as much as raw ranking.")


# ================================================================================================
# 18. ROBUSTNESS
# ================================================================================================
s = new_slide()
header(s, "Validation · robustness", "Stable across seeds; the physics feature does the work",
       "Ablation and budget sensitivity show where the signal comes from", page=18)
stats = [
    ("0.85", "mean seed Jaccard", f"minimum {STAB['min']:.2f} across 4 seeds", VIOLET),
    ("0.50 → 0.14", "AP with → without consistency", "the engineered feature is essential", ACCENT),
    ("1.00", "recall on hard violations", "all 11 impossible values caught", TEAL),
]
for i, (v, l, sub, col) in enumerate(stats):
    y = 1.98 + i * 1.30
    card(s, 0.65, y, 5.45, 1.10)
    text(s, v, 0.86, y + 0.14, 2.40, 0.40, 20, col, True)
    text(s, l, 3.25, y + 0.17, 2.65, 0.27, 9.6, INK, True)
    text(s, sub, 3.25, y + 0.46, 2.65, 0.26, 8.3, MUTED)
text(s, "Rule purity by review budget", 0.68, 5.92, 4.0, 0.24, 8.4, MUTED, True)
for i, (budget, purity) in enumerate([("0.5 %", "97 %"), ("2 %", "52 %"), ("10 %", "20 %")]):
    x = 0.65 + i * 1.85
    card(s, x, 6.20, 1.72, 0.62)
    text(s, budget, x + 0.14, 6.31, 0.72, 0.24, 8.0, MUTED, True)
    text(s, purity, x + 0.86, 6.24, 0.72, 0.34, 14, TEAL if i == 0 else ACCENT, True, align=PP_ALIGN.RIGHT)
add_image(s, FIG / "13_budget_curve.png", 6.35, 1.98, 6.30, 3.55,
          "Precision and recall against physics rules as the review budget grows.", 8.0)
card(s, 6.35, 5.90, 6.30, 0.82, fill=ACCENT_L, line=RGBColor(0xBF, 0xD7, 0xE6))
text(s, "At 2 %, 52 % of Isolation Forest flags are rule violations. At 5 %, the queue reaches deeper into valid-but-unusual records.",
     6.56, 6.07, 5.9, 0.48, 9.2, INK, spacing=1.1)
notes(s, "Robustness checks are reassuring. Seed-to-seed overlap is 0.85 on average, with a minimum of 0.82. Removing the consistency feature collapses average precision from 0.50 to 0.14. The consensus also catches all 11 hard physical impossibilities, and the budget curve behaves as expected: a tighter budget buys purity, a wider budget buys coverage.")


# ================================================================================================
# 19. RESULTS OVERVIEW
# ================================================================================================
s = new_slide()
header(s, "Results", "785 consensus flags, 815 labelled leads",
       "The queue is small relative to 39,203 scored records, but rich in evidence", page=19)
for i, (v, l, sub, col) in enumerate([
    ("785", "consensus flags", "2.0 % of scored", DANGER),
    ("815", "non-Normal records", "785 consensus + 30 other leads", VIOLET),
    ("32.6 %", "rule-linked flags", "physics violation", ACCENT),
    ("2.0 %", "review budget", "policy, not truth", TEAL),
]):
    kpi(s, 0.65 + i * 2.55, 1.98, 2.36, 1.40, v, l, sub, col, 24)
add_image(s, FIG / "05_anomaly_types.png", 0.65, 3.60, 6.10, 3.02,
          "Counts by anomaly type; Normal records are omitted from the chart.", 8.0)
card(s, 7.05, 3.60, 5.62, 1.40)
text(s, "Type mix", 7.25, 3.75, 2.0, 0.28, 10.2, MUTED, True)
for i, (name, count) in enumerate([("Suspect measurement", TYPES["Suspect measurement"]),
                                   ("Low / non-functional", TYPES["Low / non-functional"]),
                                   ("Unusual combination", TYPES["Unusual combination"]),
                                   ("Outstanding performer", TYPES["Outstanding performer"])]):
    x = 7.25 + (i % 2) * 2.70
    y = 4.12 + (i // 2) * 0.38
    text(s, f"{count}", x, y, 0.55, 0.24, 10.4, INK, True)
    text(s, name, x + 0.55, y, 2.0, 0.24, 8.0, MUTED)
card(s, 7.05, 5.20, 5.62, 1.58, fill=AMBER_L, line=RGBColor(0xF2, 0xD7, 0x9A))
text(s, "Look beyond the flag", 7.25, 5.34, 2.6, 0.28, 10.2, INK, True)
text(s, "30 non-Normal records sit outside the 2 % consensus: 27 outstanding performers and 3 rule-positive suspects. A further 25 rule-positive records are labelled Normal but reach Critical priority.",
     7.25, 5.66, 5.20, 1.02, 8.6, MUTED, spacing=1.12)
notes(s, "At the default budget the system flags 785 records. Counting residual-driven opportunities, 815 records are non-Normal. About one third of flags also break a rule. The 30 non-Normal records outside the consensus are not noise: 27 are outstanding performers and 3 are rule-positive suspects, surfaced through priority. Separately, 25 rule-positive records keep a Normal type label but still reach Critical priority. The type label describes why a record was flagged; priority decides what to review first, so the two layers can disagree without hiding evidence.")


# ================================================================================================
# 20. FLAGGED PROFILE
# ================================================================================================
s = new_slide()
header(s, "Results · profile", "Flags are low, inconsistent, and measurably different",
       "The electrical signature separates consensus flags from the normal population", page=20)
add_image(s, FIG / "07_boxplots_by_type.png", 0.65, 1.95, 12.03, 3.40,
          "Electrical metrics by anomaly type. Boxes show the median and interquartile range; points are individual records.", 8.0)
metrics = [
    ("Voc", "0.79 V", "0.96 V", DANGER),
    ("Jsc", "10.5 mA/cm²", "18.0 mA/cm²", VIOLET),
    ("FF", "0.47", "0.65", ACCENT),
    ("PCE", "6.0 %", "12.1 %", TEAL),
    ("PCE_calc", "4.1 %", "12.0 %", AMBER),
]
for i, (name, flagged, normal, col) in enumerate(metrics):
    x = 0.65 + i * 2.40
    card(s, x, 5.63, 2.22, 0.96)
    text(s, name, x + 0.16, 5.75, 1.0, 0.24, 8.8, MUTED, True)
    text(s, flagged, x + 0.16, 6.03, 1.02, 0.30, 11.6, col, True)
    text(s, f"vs {normal}", x + 1.12, 6.09, 0.96, 0.24, 7.6, MUTED)
text(s, "The PCE_calc gap is the signature: flagged records report more efficiency than Voc × Jsc × FF supports.",
     0.65, 6.78, 12.0, 0.24, 8.8, MUTED, italic=True)
notes(s, "The profile confirms the flags are not just statistically odd; they look different physically. Flagged records have lower voltage, current and fill factor. The most telling gap is PCE_calc: the efficiency implied by Voc, Jsc and FF is 4.1% on average, but the reported PCE is 6.0%. That is the signature of internally inconsistent records.")


# ================================================================================================
# 21. PRIORITY QUEUE
# ================================================================================================
s = new_slide()
header(s, "Review queue", "The top of the queue is unambiguous",
       "Top consensus-flagged records, sorted by review priority", page=21)
top = SC[SC.flag_consensus].nlargest(5, "review_priority")
rows = [["Row", "PCE", "Voc", "Jsc", "FF", "Models", "Priority", "Why flagged"]]
for r in top.itertuples():
    why = str(r.why_flagged)
    if len(why) > 68:
        why = why[:65] + "…"
    rows.append([str(int(r.source_row)), f"{r.PCE:.2f}", f"{r.Voc:.3f}", f"{r.Jsc:.2f}",
                 f"{r.FF:.3f}", f"{int(r.n_models_flagging)}/5", f"{r.review_priority:.1f}", why])
add_table(s, rows, 0.65, 1.98, 12.03, 3.15, [0.72, 0.72, 0.78, 0.78, 0.72, 0.78, 0.90, 6.63], 8.6,
          row_height=0.48, aligns=[PP_ALIGN.CENTER] * 7 + [PP_ALIGN.LEFT], bold_first_col=False)
card(s, 0.65, 5.38, 8.20, 1.35, fill=DANGER_L, line=RGBColor(0xF0, 0xC2, 0xC7))
text(s, "All five break PCE = Voc × Jsc × FF or a physical limit.", 0.88, 5.54, 7.7, 0.30, 11.2, DANGER, True)
text(s, "Examples: Voc = 4.05 V; Jsc = 0.055 mA/cm²; PCE = 36.2 %; FF = 0.09. These are check-the-source-paper cases, not subtle statistical drift.",
     0.88, 5.92, 7.7, 0.62, 9.2, INK, spacing=1.12)
card(s, 9.05, 5.38, 3.62, 1.35)
text(s, "108", 9.25, 5.50, 1.0, 0.42, 22, DANGER, True)
text(s, "Critical", 10.22, 5.56, 1.2, 0.26, 9.6, INK, True)
text(s, "25 rule-positive records outside the 2 % budget", 9.25, 6.02, 3.2, 0.50, 8.4, MUTED, spacing=1.1)
text(s, "Priority is not a defect probability. It is an ordering of evidence for human review.",
     0.65, 6.80, 12.0, 0.24, 8.5, MUTED, italic=True)
notes(s, "This is what the reviewer sees at the top of the queue. Every one of the top five is a suspect measurement with a physically implausible value: 4.05 V, 0.055 mA/cm2, 36.2% PCE, a fill factor of 0.09. The priority ordering puts the most defensible records first. 108 records are Critical, including 25 rule-positive records outside the 2% consensus budget.")


# ================================================================================================
# 22. ENRICHMENT
# ================================================================================================
s = new_slide()
header(s, "Materials & process", "Tin chemistry and bromide recipes stand out",
       "Enrichment asks which categories are over-represented among flags", page=22)
add_image(s, FIG / "08_enrichment.png", 0.65, 1.98, 6.55, 3.75,
          "Categories with the highest lift among consensus flags; minimum 30 records per category.", 8.0)
rows = [["Category", "Records", "Flag rate", "Lift"]]
for r in ENR.head(6).itertuples():
    cat = str(r.category)
    if len(cat) > 26:
        cat = cat[:24] + "…"
    rows.append([cat, f"{r.n_records:,}", f"{r.flag_rate:.1%}", f"{r.lift:.1f}×"])
add_table(s, rows, 7.45, 1.98, 5.22, 2.90, [2.25, 0.95, 1.05, 0.97], 8.4, row_height=0.36, bold_first_col=True)
card(s, 7.45, 5.06, 5.22, 1.68, fill=TEAL_L, line=RGBColor(0xB9, 0xDF, 0xDA))
text(s, "Tin-based (Pb-free)", 7.66, 5.20, 2.8, 0.28, 10.0, TEAL, True)
text(s, "14.0 % flag rate · 7.0× lift", 7.66, 5.50, 4.5, 0.26, 9.0, INK, True)
text(s, "CsSnI reaches 24.7 % and 12.3× lift. Tin perovskites oxidise easily and are known to give low, erratic voltage — plausible chemistry, but association is not causation.",
     7.66, 5.82, 4.80, 0.78, 8.5, MUTED, spacing=1.12)
text(s, "All listed rows remain significant after Bonferroni correction against the base flag rate.",
     0.65, 6.38, 6.5, 0.28, 8.4, MUTED, italic=True)
notes(s, "Enrichment is descriptive, not causal. The strongest signal is tin-based chemistry: 14% flag rate and 7x lift, with CsSnI reaching 24.7% and 12.3x. Bromide recipes and DMF/methanol deposition also stand out. All listed rows survive Bonferroni correction and categories under 30 records are excluded.")


# ================================================================================================
# 23. OPPORTUNITIES
# ================================================================================================
s = new_slide()
header(s, "Opportunities", "Rare wins and rare recipes",
       "The same pipeline surfaces potential over-performers and exotic process combinations", page=23)
card(s, 0.65, 1.98, 5.55, 1.55, fill=AMBER_L, line=RGBColor(0xF2, 0xD7, 0x9A))
text(s, str(len(OUTP)), 0.88, 2.10, 0.85, 0.55, 30, AMBER, True)
text(s, "outstanding performers", 1.82, 2.18, 3.8, 0.28, 11.4, INK, True)
text(s, f"{OUTP['PCE'].mean():.1f} % reported vs {OUTP['pce_expected'].mean():.1f} % expected", 1.82, 2.55, 4.0, 0.26, 9.4, MUTED)
text(s, "23 nip · 18 MA-based · 21 list additive as Unknown", 1.82, 2.90, 4.0, 0.26, 8.6, MUTED)
bullets(s, [
    "**726** records with |residual z| > 3.5: 50 over, 676 under.",
    "Check certification, hysteresis, active area and missing metadata.",
    "A high residual is a reason to look — not proof of a record result.",
], 0.68, 3.85, 5.45, 1.55, 9.4, INK, AMBER, gap=6)
text(s, "K-MEANS · EXPLORATORY", 0.68, 5.55, 2.8, 0.24, 8.2, MUTED, True)
for i, (cid, v) in enumerate(KMEANS.items()):
    x = 0.65 + i * 1.85
    card(s, x, 5.85, 1.72, 0.85)
    text(s, f"{v['count']:,}", x + 0.12, 5.95, 1.48, 0.30, 14, ACCENT if i == 2 else VIOLET, True)
    text(s, f"{v['mean']:.1%} flag rate", x + 0.12, 6.27, 1.48, 0.22, 7.8, MUTED)
add_image(s, FIG / "11_kmeans_pca.png", 6.45, 1.98, 6.18, 2.35,
          "K-Means clusters (left) and consensus flags (right) in PCA space.", 8.0)
text(s, "The small clusters contain the inconsistent records: 13.4 % and 7.6 % flag rates, versus 0.9 % in the large cluster.",
     6.45, 4.62, 6.15, 0.55, 9.2, MUTED, spacing=1.12)
card(s, 6.45, 5.35, 6.18, 1.38, fill=WHITE)
text(s, "Why this matters", 6.65, 5.48, 2.0, 0.26, 9.6, INK, True)
text(s, "The same evidence supports two different decisions: verify a suspect record, or investigate a genuinely promising one. The dashboard keeps both in the same review workflow.",
     6.65, 5.80, 5.75, 0.78, 9.0, MUTED, spacing=1.14)
notes(s, "Not every flag is a problem. 29 cells outperform what their recipe predicts, averaging 18.5% versus 7.3% expected. Many have incomplete additive metadata, so the expectation may be pessimistic. K-Means confirms the flags sit in small, inconsistent clusters rather than the mainstream population. The same queue supports both verification and discovery.")


# ================================================================================================
# 24. DASHBOARD
# ================================================================================================
s = new_slide()
header(s, "Product", "A dashboard built around the review decision",
       "Eight tabs, live scoring and a persistent human review log", page=24)
for i, (v, l, col) in enumerate([("8", "workflow tabs", ACCENT), ("87 MB", "scoring bundle", VIOLET), ("SQLite", "review persistence", TEAL)]):
    x = 0.65 + i * 4.10
    card(s, x, 1.96, 3.84, 0.78)
    text(s, v, x + 0.20, 2.08, 1.10, 0.34, 19, col, True)
    text(s, l, x + 1.35, 2.18, 2.3, 0.26, 9.4, MUTED, True)
shots = [
    ("Overview", SHOTS / "dashboard_overview.png", "KPIs, type mix, priority queue"),
    ("Review queue", SHOTS / "dashboard_review.png", "Reasons, drivers, decisions"),
    ("Score new data", SHOTS / "dashboard_score.png", "Live bundle scoring"),
]
for i, (name, path, sub) in enumerate(shots):
    x = 0.65 + i * 4.10
    add_image(s, path, x, 3.00, 3.84, 2.40)
    text(s, name, x, 5.48, 3.84, 0.28, 10.6, INK, True)
    text(s, sub, x, 5.78, 3.84, 0.24, 8.4, MUTED)
text(s, "Overview  ·  Review queue  ·  Explore  ·  Model lab  ·  Materials & process  ·  Data quality  ·  Score new data  ·  About / method",
     0.65, 6.35, 12.03, 0.28, 8.4, MUTED, align=PP_ALIGN.CENTER)
text(s, "Screenshots from the live app running against the full 42,443-row results.",
     0.65, 6.70, 12.03, 0.24, 8.2, MUTED, italic=True, align=PP_ALIGN.CENTER)
notes(s, "The dashboard is not a chart gallery. It is a review workflow: overview, queue, exploration, model lab, materials, data quality, live scoring and method. The review decision is written to SQLite and survives reruns. The Score new data tab uses the saved bundle with stored thresholds, so a new upload is not forced to a 2% flag rate.")


# ================================================================================================
# 25. CONCLUSION
# ================================================================================================
s = new_slide(NAVY)
for cx, cy, d, col in [(10.2, -1.2, 4.6, RGBColor(0x1A, 0x4C, 0x70)), (11.8, 2.0, 2.2, RGBColor(0x6D, 0x5B, 0xD0))]:
    ring = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx), Inches(cy), Inches(d), Inches(d))
    ring.fill.background()
    ring.line.color.rgb = col
    ring.line.width = Pt(1.1)
    ring.shadow.inherit = False
text(s, "WHAT WE DELIVERED", 0.90, 0.92, 6.0, 0.28, 9.6, RGBColor(0x9E, 0xD0, 0xE8), True)
text(s, "A trustworthy anomaly review system", 0.88, 1.22, 8.6, 0.62, 30, WHITE, True)
text(s, "Not a black-box score: consensus, physics, explanations and a workflow.",
     0.90, 1.92, 8.5, 0.36, 12.5, RGBColor(0xD7, 0xE3, 0xEE))
# three cards
cols = [
    ("Trustworthy detection", ACCENT, ["5-detector consensus", "graded physics rules", "stability + ablation"]),
    ("Actionable triage", VIOLET, ["108 Critical reviews", "reasons and drivers", "SQLite review log"]),
    ("Reusable product", TEAL, ["saved scoring bundle", "8-tab dashboard", "DOCX + tests"]),
]
for i, (title, col, items) in enumerate(cols):
    x = 0.90 + i * 3.95
    card(s, x, 2.65, 3.65, 2.60, fill=RGBColor(0x12, 0x3E, 0x5C), line=col, line_w=1.2)
    text(s, title, x + 0.22, 2.84, 3.2, 0.30, 12.2, WHITE, True)
    bullets(s, items, x + 0.22, 3.30, 3.15, 1.70, 10.0, RGBColor(0xD7, 0xE3, 0xEE), col, gap=6, bullet="·  ")
text(s, "Next", 0.90, 5.55, 1.0, 0.26, 10.0, RGBColor(0x9E, 0xD0, 0xE8), True)
text(s, "Paper-grouped validation  ·  tandem flag  ·  VAE  ·  SHAP  ·  expert labels  ·  priority calibration",
     0.90, 5.88, 11.7, 0.30, 11.0, WHITE)
accent_bar(s, 0.90, 6.45, 1.20, 0.06, VIOLET)
text(s, "A flag is a lead for a human to check.", 0.90, 6.62, 6.5, 0.34, 14.0, WHITE, True, italic=True)
text(s, "Thank you  ·  Questions", 9.55, 6.62, 3.2, 0.34, 12.0, RGBColor(0x9E, 0xD0, 0xE8), align=PP_ALIGN.RIGHT)
notes(s, "To close: the deliverable is a trustworthy anomaly review system, not a single score. Detection is consensus-based and physics-aware; triage is explicit and workflow-oriented; and the product is reusable through the bundle, dashboard and review log. Next steps are paper-grouped validation, a tandem flag, a real VAE, SHAP, expert labels and calibration of the priority weights. Thank you — questions welcome.")


prs.save(OUT)
print(f"saved: {OUT}")
print(f"slides: {len(prs.slides)}")
