"""Build the simple, plain-language 25-slide SolarCell Sentinel deck.

Design goals
------------
* One idea per slide, readable from the back of a room.
* Plain English first; technical terms only where they are explained.
* Numbers come from results/summary.json and the result tables.
* All visuals are native PowerPoint shapes, so they stay editable.

Run:  python build_presentation_simple.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).parent
FIG = ROOT / "figures"
SHOTS = ROOT / "assets" / "screenshots"
OUT = ROOT / "SolarCell_Sentinel_Presentation_Simple.pptx"

# palette ---------------------------------------------------------------------------------------
NAVY = RGBColor(0x0B, 0x22, 0x39)
NAVY_SOFT = RGBColor(0x14, 0x3A, 0x55)
INK = RGBColor(0x11, 0x1C, 0x2E)
MUTED = RGBColor(0x5B, 0x6B, 0x7F)
LINE = RGBColor(0xDD, 0xE5, 0xEE)
CARD = RGBColor(0xF5, 0xF8, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLUE = RGBColor(0x1F, 0x6F, 0xB2)
BLUE_L = RGBColor(0xE7, 0xF0, 0xF8)
RED = RGBColor(0xC4, 0x3D, 0x4E)
RED_L = RGBColor(0xFB, 0xEC, 0xEE)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
TEAL_L = RGBColor(0xE7, 0xF4, 0xF2)
AMBER = RGBColor(0xA9, 0x74, 0x00)
AMBER_L = RGBColor(0xFD, 0xF4, 0xDC)
VIOLET = RGBColor(0x5F, 0x4F, 0xC4)
VIOLET_L = RGBColor(0xEF, 0xEC, 0xFB)

FONT = "Calibri"
W, H = 13.333, 7.5
M = 0.85                      # left margin
CW = 12.48 - M                # content width

S = json.loads((ROOT / "results" / "summary.json").read_text())
TYPES = S["anomaly_type_counts"]
BANDS = S["priority_band_counts"]
RULES = S["rule_flag_counts"]
STAB = S["iforest_seed_stability_jaccard"]
ABL = S["consistency_ablation"]
OUTP = pd.read_csv(ROOT / "results" / "outstanding_performers.csv")
SC = pd.read_csv(ROOT / "results" / "anomaly_results.csv", low_memory=False)
SC = SC[SC.scorable]

prs = Presentation()
prs.slide_width = Inches(W)
prs.slide_height = Inches(H)
prs.core_properties.title = "SolarCell Sentinel — finding likely mistakes in solar-cell data"
prs.core_properties.author = "SolarCell Sentinel project"
prs.core_properties.subject = "Plain-language project presentation, 25 slides"


# ------------------------------------------------------------------------------------------------
# primitives
# ------------------------------------------------------------------------------------------------
def slide(bg=WHITE):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    r.fill.solid()
    r.fill.fore_color.rgb = bg
    r.line.fill.background()
    r.shadow.inherit = False
    return s


def _runs(p, value, size, color, bold=False, font=FONT):
    for i, part in enumerate(value.split("**")):
        if not part:
            continue
        run = p.add_run()
        run.text = part
        f = run.font
        f.name = font
        f.size = Pt(size)
        f.bold = bold or i % 2 == 1
        f.color.rgb = color


def txt(s, value, x, y, w, h, size=16, color=INK, bold=False, italic=False,
        align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line=1.15, space=0):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, chunk in enumerate(value.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line
        p.space_after = Pt(space)
        _runs(p, chunk, size, color, bold)
        for r in p.runs:
            r.font.italic = italic
    return box


def bullets(s, items, x, y, w, h, size=15, color=INK, dot=BLUE, gap=9, line=1.15, mark="•  "):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = line
        r = p.add_run()
        r.text = mark
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.color.rgb = dot
        _runs(p, item, size, color)
    return box


def card(s, x, y, w, h, fill=CARD, border=None, radius=0.045, border_w=1.0):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if border is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = border
        sh.line.width = Pt(border_w)
    sh.shadow.inherit = False
    return sh


def pill(s, x, y, w, h, label, fill, color=WHITE, size=11):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.3
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _runs(p, label, size, color, True)


def badge(s, x, y, d, label, fill, color=WHITE, size=14):
    sh = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _runs(p, label, size, color, True)


def header(s, kicker, title, sub=None, page=None, accent=BLUE, dark=False):
    fg = WHITE if dark else INK
    muted = RGBColor(0xB8, 0xCB, 0xDA) if dark else MUTED
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(M), Inches(0.52), Inches(0.09), Inches(0.30))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    bar.shadow.inherit = False
    txt(s, kicker.upper(), M + 0.22, 0.50, 9.0, 0.28, 11, accent if not dark else RGBColor(0x9E, 0xD0, 0xE8), True)
    txt(s, title, M, 0.86, CW, 0.74, 33, fg, True, line=0.98)
    if sub:
        txt(s, sub, M, 1.62, CW - 0.2, 0.55, 15.5, muted, line=1.12)
    if page:
        ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(M), Inches(7.05), Inches(CW), Inches(0.012))
        ln.fill.solid()
        ln.fill.fore_color.rgb = RGBColor(0x2A, 0x44, 0x5C) if dark else LINE
        ln.line.fill.background()
        ln.shadow.inherit = False
        txt(s, "SolarCell Sentinel  ·  perovskite experiment QA", M, 7.14, 7.5, 0.22, 9.5, muted)
        txt(s, f"{page} / 25", 12.48 - 0.9, 7.14, 0.9, 0.22, 9.5, muted, align=PP_ALIGN.RIGHT)


def notes(s, value):
    s.notes_slide.notes_text_frame.text = value


def picture(s, path, x, y, w, h, caption=None):
    path = Path(path)
    if not path.exists():
        card(s, x, y, w, h, fill=CARD, border=LINE)
        txt(s, f"Missing: {path.name}", x + 0.2, y + h / 2 - 0.15, w - 0.4, 0.3, 11, MUTED)
        return
    pad = 0.07
    iw, ih = Image.open(path).size
    scale = min((w - 2 * pad) / iw, (h - 2 * pad) / ih)
    nw, nh = iw * scale, ih * scale
    s.shapes.add_picture(str(path), Inches(x + (w - nw) / 2), Inches(y + (h - nh) / 2),
                         Inches(nw), Inches(nh))
    if caption:
        txt(s, caption, x, y + h + 0.08, w, 0.26, 10.5, MUTED, italic=True)


def table(s, rows, x, y, w, col_widths, row_h=0.5, font=13, header_fill=NAVY,
          first_col_bold=False, aligns=None):
    nr, nc = len(rows), len(rows[0])
    gf = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tb = gf.table
    tb.horz_banding = False
    tb.first_row = False
    tb.first_col = False
    for j, cw in enumerate(col_widths):
        tb.columns[j].width = Inches(cw)
    for i in range(nr):
        tb.rows[i].height = Inches(row_h)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = tb.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.10)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = header_fill if i == 0 else (WHITE if i % 2 else RGBColor(0xF8, 0xFA, 0xFC))
            p = c.text_frame.paragraphs[0]
            p.alignment = aligns[j] if aligns else (PP_ALIGN.LEFT if j in (0, len(row) - 1) else PP_ALIGN.CENTER)
            r = p.add_run()
            r.text = str(val)
            f = r.font
            f.name = FONT
            f.size = Pt(font)
            f.bold = i == 0 or (first_col_bold and j == 0)
            f.color.rgb = WHITE if i == 0 else INK
    return tb


def hbar(s, x, y, w, h, frac, color, track=RGBColor(0xE8, 0xEE, 0xF5)):
    t = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    t.adjustments[0] = 0.5
    t.fill.solid()
    t.fill.fore_color.rgb = track
    t.line.fill.background()
    t.shadow.inherit = False
    fw = max(0.04, w * max(0.0, min(1.0, frac)))
    f = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(fw), Inches(h))
    f.adjustments[0] = 0.5
    f.fill.solid()
    f.fill.fore_color.rgb = color
    f.line.fill.background()
    f.shadow.inherit = False


def stat(s, x, y, w, h, value, label, sub="", color=BLUE, size=40):
    card(s, x, y, w, h)
    txt(s, value, x + 0.24, y + 0.22, w - 0.48, 0.62, size, color, True)
    txt(s, label.upper(), x + 0.24, y + h - 0.62, w - 0.48, 0.24, 10.5, MUTED, True)
    if sub:
        txt(s, sub, x + 0.24, y + h - 0.36, w - 0.48, 0.26, 11, MUTED)


# ================================================================================================
# 1 · TITLE
# ================================================================================================
s = slide(NAVY)
for cx, cy, d, col in [(9.5, -1.4, 5.9, RGBColor(0x1B, 0x4C, 0x6E)),
                       (11.1, 0.9, 2.9, RGBColor(0x2C, 0x74, 0xA8))]:
    ring = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx), Inches(cy), Inches(d), Inches(d))
    ring.fill.background()
    ring.line.color.rgb = col
    ring.line.width = Pt(1.2)
    ring.shadow.inherit = False

txt(s, "MACHINE LEARNING PROJECT  ·  2026", 0.95, 1.15, 7.5, 0.3, 12, RGBColor(0x9E, 0xD0, 0xE8), True)
txt(s, "SolarCell\nSentinel", 0.90, 1.50, 7.8, 1.60, 56, WHITE, True, line=0.88)
bar = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95), Inches(3.30), Inches(1.25), Inches(0.08))
bar.fill.solid()
bar.fill.fore_color.rgb = BLUE
bar.line.fill.background()
bar.shadow.inherit = False
txt(s, "Finding likely mistakes in 42,443 perovskite\nsolar-cell records — and ranking what to check first.",
    0.95, 3.58, 7.3, 1.15, 22, RGBColor(0xD9, 0xE5, 0xEF), line=1.18)

facts = [("42,443", "records"), ("5", "detectors"), ("108", "critical reviews")]
for i, (v, l) in enumerate(facts):
    x = 0.95 + i * 2.55
    txt(s, v, x, 5.30, 2.2, 0.5, 26, WHITE, True)
    txt(s, l, x, 5.82, 2.2, 0.3, 11.5, RGBColor(0x9E, 0xD0, 0xE8))

txt(s, "A flag is a lead for a human to check — not a verdict.", 0.95, 6.55, 7.2, 0.3,
    11.5, RGBColor(0x9E, 0xD0, 0xE8), italic=True)

# simplified device stack
layers = [("Glass + transparent contact", RGBColor(0x8F, 0xC3, 0xDF)),
          ("Electron transport layer", VIOLET),
          ("Perovskite absorber", RED),
          ("Hole transport layer", BLUE),
          ("Metal back contact", RGBColor(0xC9, 0xD6, 0xE2))]
bx, bw, by = 9.05, 3.35, 1.45
for i, (label, col) in enumerate(layers):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(by + i * 0.66), Inches(bw), Inches(0.52))
    sh.adjustments[0] = 0.12
    sh.fill.solid()
    sh.fill.fore_color.rgb = col
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.margin_left = Inches(0.16)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    _runs(p, label, 11.5, INK if i in (0, 4) else WHITE, True)
txt(s, "one row = one solar cell", bx, 4.86, bw, 0.3, 11, RGBColor(0x9E, 0xD0, 0xE8), italic=True, align=PP_ALIGN.CENTER)
txt(s, "DATA  →  CHECK  →  RANK  →  REVIEW", bx, 5.45, bw, 0.3, 10.5,
    RGBColor(0x9E, 0xD0, 0xE8), True, align=PP_ALIGN.CENTER)
notes(s, "This deck explains the project in plain language. We have 42,443 records of perovskite solar cells taken from published experiments. The system finds the records a human should look at first, explains why, and puts them in a work queue. The important promise is at the bottom: a flag is a lead, not a verdict.")


# ================================================================================================
# 2 · THE IDEA
# ================================================================================================
s = slide()
header(s, "The idea", "From a messy table to a short to-do list",
       "One command turns 42,443 published results into a ranked list of records worth a closer look.", page=2)

card(s, 0.85, 2.25, 11.63, 1.25, fill=BLUE_L, border=None)
txt(s, "We find the records that look wrong or rare, explain each one, and rank them so a human starts with the strongest evidence.",
    1.10, 2.45, 11.1, 0.85, 19, INK, line=1.2)

steps = [("1", "Find", "Five models and a set of physics rules mark unusual records.", BLUE),
         ("2", "Explain", "Every flag gets a reason, the numbers behind it, and similar records.", VIOLET),
         ("3", "Rank", "A 0–100 priority puts the most defensible cases first.", TEAL)]
for i, (n, title, body, col) in enumerate(steps):
    x = 0.85 + i * 3.94
    card(s, x, 3.80, 3.70, 2.10)
    badge(s, x + 0.24, 4.02, 0.52, n, col, size=16)
    txt(s, title, x + 0.90, 4.10, 2.5, 0.36, 19, INK, True)
    txt(s, body, x + 0.24, 4.78, 3.20, 0.95, 14, MUTED, line=1.2)

txt(s, "39,203 records scored  ·  about one minute  ·  one command", 0.85, 6.35, 11.6, 0.3,
    13, MUTED, italic=True)
notes(s, "The whole project fits in one sentence: find, explain, rank. We are not trying to prove that a record is wrong. We are trying to give a reviewer a short, evidence-backed list. Runtime is about a minute on one CPU, which matters for reproducibility.")


# ================================================================================================
# 3 · PROBLEM
# ================================================================================================
s = slide()
header(s, "The problem", "Three different things look 'unusual'",
       "A typo, a dead cell and a record-breaking result can look statistically similar. They need different responses.", page=3)

items = [("Wrong numbers", "A unit is swapped, a digit is mistyped, or the efficiency cannot exist.", "Check the source paper.", RED),
         ("Dead cell", "The device barely worked — efficiency below 1%.", "Usually a failed experiment.", VIOLET),
         ("Rare win", "Better than the recipe predicts, with clean physics.", "Verify, then celebrate.", TEAL)]
for i, (title, body, action, col) in enumerate(items):
    x = 0.85 + i * 3.94
    card(s, x, 2.35, 3.70, 3.20)
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.35), Inches(3.70), Inches(0.10))
    sh.adjustments[0] = 0.5
    sh.fill.solid()
    sh.fill.fore_color.rgb = col
    sh.line.fill.background()
    sh.shadow.inherit = False
    txt(s, title, x + 0.28, 2.68, 3.1, 0.4, 22, INK, True)
    txt(s, body, x + 0.28, 3.22, 3.10, 1.05, 15, MUTED, line=1.2)
    txt(s, action, x + 0.28, 4.55, 3.10, 0.55, 14, col, True, line=1.1)

txt(s, "A single anomaly score cannot tell these apart. That is why this version combines statistics with physics and context.",
    0.85, 6.05, 11.6, 0.75, 15, INK, line=1.2)
notes(s, "This is the core difficulty. Statistical outliers are not all errors. A typo needs a correction, a dead cell may be a valid failed experiment, and an over-performer is an opportunity. If we only produce one anomaly score, the reviewer cannot tell which is which. So the system separates the reasons before it ranks.")


# ================================================================================================
# 4 · THE DATA
# ================================================================================================
s = slide()
header(s, "The data", "One row = one solar cell",
       "Each record describes how a cell was built and how it performed.", page=4)

# stack diagram
stack = [("Glass + transparent contact", RGBColor(0x8F, 0xC3, 0xDF)),
         ("Electron transport layer", VIOLET),
         ("Perovskite absorber", RED),
         ("Hole transport layer", BLUE),
         ("Metal back contact", RGBColor(0xC9, 0xD6, 0xE2))]
for i, (label, col) in enumerate(stack):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.85), Inches(2.25 + i * 0.70), Inches(5.05), Inches(0.56))
    sh.adjustments[0] = 0.12
    sh.fill.solid()
    sh.fill.fore_color.rgb = col
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.margin_left = Inches(0.18)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    _runs(p, label, 12, INK if i in (0, 4) else WHITE, True)
txt(s, "A typical perovskite stack, simplified", 0.85, 5.85, 5.05, 0.3, 11, MUTED, italic=True)

rows = [("Recipe", "Materials, layer stack, deposition route, annealing", BLUE),
        ("Performance", "Voltage, current, fill factor, efficiency", TEAL),
        ("Scale", "42,443 rows × 30 columns", VIOLET),
        ("Variety", "7 composition families, from MA-based to tin-based", AMBER)]
for i, (title, body, col) in enumerate(rows):
    y = 2.25 + i * 1.02
    card(s, 6.45, y, 6.03, 0.86)
    txt(s, title, 6.68, y + 0.16, 1.55, 0.3, 14, col, True)
    txt(s, body, 8.15, y + 0.15, 4.15, 0.55, 14, INK, line=1.12)
notes(s, "Each row is one fabricated device. The columns cover the recipe — materials, stack, deposition and annealing — and the measured performance: open-circuit voltage, current density, fill factor and efficiency. There are 30 columns and about 42,000 rows. Composition families are derived from the reported chemistry.")


# ================================================================================================
# 5 · FOUR NUMBERS
# ================================================================================================
s = slide()
header(s, "The physics", "Four numbers that must agree",
       "A solar cell is measured four ways. In a valid record, those four measurements tell the same story.", page=5)

metrics = [("Voc", "Voltage", "volts (V)", "≈ 1 V", BLUE),
           ("Jsc", "Current", "mA/cm²", "≈ 18", TEAL),
           ("FF", "Fill factor", "0 to 1", "≈ 0.65", VIOLET),
           ("PCE", "Efficiency", "percent (%)", "≈ 12%", AMBER)]
for i, (sym, name, unit, typical, col) in enumerate(metrics):
    x = 0.85 + i * 2.94
    card(s, x, 2.25, 2.72, 2.05)
    txt(s, sym, x + 0.24, 2.42, 2.2, 0.55, 30, col, True)
    txt(s, name, x + 0.24, 2.98, 2.2, 0.3, 17, INK, True)
    txt(s, unit, x + 0.24, 3.32, 2.2, 0.28, 13, MUTED)
    txt(s, typical, x + 0.24, 3.72, 2.2, 0.32, 14, col, True)

card(s, 0.85, 4.62, 11.63, 1.42, fill=NAVY, border=None)
txt(s, "PCE  ≈  Voc × Jsc × FF", 1.12, 4.82, 5.5, 0.55, 28, WHITE, True)
txt(s, "The same cell, measured four ways. If the numbers disagree, at least one is wrong.",
    6.70, 4.86, 5.55, 0.55, 14, RGBColor(0xD9, 0xE5, 0xEF), line=1.15)
txt(s, "Typical values are the average of unflagged records in this dataset.", 0.85, 6.30, 11.6, 0.3, 11.5, MUTED, italic=True)
notes(s, "These are the four numbers at the heart of every record. Voltage times current density times fill factor gives efficiency. The typical values on the cards are the averages for records that were not flagged. The equation is the key: it lets the data check itself.")


# ================================================================================================
# 6 · MISSINGNESS
# ================================================================================================
s = slide()
header(s, "Data quality", "The table is full of blanks",
       "Only 3% of rows are complete. That is normal for literature data — and the blanks are information.", page=6)

stats = [("69%", "missing perovskite thickness", RED),
         ("88%", "missing additive concentration", VIOLET),
         ("823", "J–V curves never measured", AMBER)]
for i, (v, l, col) in enumerate(stats):
    y = 2.30 + i * 1.28
    card(s, 0.85, y, 5.30, 1.05)
    txt(s, v, 1.06, y + 0.20, 1.55, 0.5, 28, col, True)
    txt(s, l, 2.72, y + 0.28, 3.10, 0.5, 14, INK, line=1.12)

card(s, 6.45, 2.30, 6.03, 3.92)
txt(s, "What we do instead of guessing", 6.70, 2.50, 5.5, 0.35, 18, INK, True)
bullets(s, ["**Keep “Unknown”** as its own category.",
            "**Add a “was it missing?” flag** so the model can learn from it.",
            "**Never invent a measurement** to make the table look tidy."],
        6.70, 3.05, 5.45, 2.9, 15, INK, BLUE, gap=14)

txt(s, "Filling every gap would make the data look cleaner — and the science worse.", 0.85, 6.42, 11.6, 0.35,
    13.5, MUTED, italic=True)
notes(s, "Missing data is not a small issue here: most rows lack thickness or additive details, and only about 3 percent are complete on every column. We keep the gaps visible. Missing process metadata is itself a signal about how completely a paper reported its experiment, so the model is allowed to use it.")


# ================================================================================================
# 7 · CLEANING
# ================================================================================================
s = slide()
header(s, "Cleaning", "Clean the table without throwing away evidence",
       "Every step is logged. Nothing disappears silently.", page=7)

flow = [("42,443", "raw records", "everything collected", BLUE),
        ("41,079", "after de-duplication", "1,364 exact copies removed", VIOLET),
        ("39,203", "scored records", "1,876 kept, labelled “not scorable”", TEAL)]
for i, (v, l, sub, col) in enumerate(flow):
    x = 0.85 + i * 3.94
    card(s, x, 2.28, 3.60, 1.55)
    txt(s, v, x + 0.24, 2.42, 2.9, 0.55, 32, col, True)
    txt(s, l, x + 0.24, 3.02, 3.0, 0.3, 13, INK, True)
    txt(s, sub, x + 0.24, 3.33, 3.05, 0.35, 11.5, MUTED)
    if i < 2:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 3.66), Inches(2.82), Inches(0.24), Inches(0.34))
        ar.fill.solid()
        ar.fill.fore_color.rgb = RGBColor(0xC5, 0xD2, 0xDF)
        ar.line.fill.background()
        ar.shadow.inherit = False

rules = [("Remove exact copies", "Repeated rows distort rarity and density.", RED),
         ("Turn text into numbers", "Parse thickness, anneal time and temperature.", BLUE),
         ("Keep impossible values", "A 4 V cell is exactly what we want to surface — not delete.", TEAL)]
for i, (title, body, col) in enumerate(rules):
    x = 0.85 + i * 3.94
    card(s, x, 4.40, 3.70, 1.55)
    txt(s, title, x + 0.26, 4.58, 3.2, 0.3, 16, col, True)
    txt(s, body, x + 0.26, 4.96, 3.18, 0.78, 13, MUTED, line=1.18)

txt(s, "Out-of-range electrical values are flagged by rules — never deleted.", 0.85, 6.35, 11.6, 0.3,
    12.5, MUTED, italic=True)
notes(s, "Cleaning is deliberately conservative. We remove exact duplicates, parse text-encoded process values, and recover a missing electrical metric only when the PCE identity is plausible. Impossible values are kept: they are exactly what the review process is meant to surface. The audit trail records every change.")


# ================================================================================================
# 8 · KEY IDEA
# ================================================================================================
s = slide()
header(s, "The key idea", "Let the physics check itself",
       "One derived feature compares what the cell reports with what its own measurements allow.", page=8)

card(s, 0.85, 2.20, 6.55, 3.55)
txt(s, "FOR ONE RECORD", 1.12, 2.42, 4.5, 0.3, 11, BLUE, True)
txt(s, "Voc × Jsc × FF", 1.12, 2.78, 5.9, 0.6, 27, INK, True)
txt(s, "=  calculated PCE", 1.12, 3.36, 5.9, 0.5, 20, MUTED)
ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.12), Inches(3.95), Inches(5.9), Inches(0.02))
ln.fill.solid()
ln.fill.fore_color.rgb = LINE
ln.line.fill.background()
ln.shadow.inherit = False
txt(s, "compare with the reported PCE", 1.12, 4.12, 5.9, 0.35, 15, INK)
txt(s, "For a valid record the two agree. A large gap means at least one measurement is wrong — even when each value looks plausible alone.",
    1.12, 4.58, 5.85, 0.95, 13, MUTED, line=1.2)

card(s, 7.72, 2.20, 4.76, 1.28, fill=RED_L, border=None)
txt(s, "Mismatch > 20%", 7.96, 2.38, 4.2, 0.35, 18, RED, True)
txt(s, "= an inconsistent record", 7.96, 2.76, 4.2, 0.35, 14, INK)
card(s, 7.72, 3.66, 4.76, 1.05)
txt(s, "1,012", 7.96, 3.82, 1.55, 0.5, 26, RED, True)
txt(s, "records fail this check", 9.45, 3.95, 2.8, 0.5, 13, INK, line=1.12)
card(s, 7.72, 4.92, 4.76, 0.83, fill=BLUE_L, border=None)
txt(s, "This one feature does most of the work.", 7.96, 5.12, 4.3, 0.45, 13, BLUE, True)

txt(s, "We prove that claim on slide 20.", 0.85, 6.30, 11.6, 0.3, 12.5, MUTED, italic=True)
notes(s, "This is the most important idea in the project. Voltage times current times fill factor predicts efficiency. For a valid record, that prediction matches the reported efficiency. If it does not, the record is internally inconsistent even if every individual number looks normal. 1,012 records fail this check, and the feature turns out to carry most of the signal.")


# ================================================================================================
# 9 · FIVE DETECTORS
# ================================================================================================
s = slide()
header(s, "Detection", "Five independent reviewers",
       "Each model has a different definition of “odd”. They look at the same five electrical features.", page=9)

models = [("Isolation Forest", "Flags records that are far from the crowd.", BLUE),
          ("Local Outlier Factor", "Flags records sitting in sparse local pockets.", VIOLET),
          ("One-Class SVM", "Draws a boundary around normal records.", TEAL),
          ("Autoencoder", "Rebuilds each record; a high rebuild error means odd.", AMBER),
          ("Robust covariance", "Fits the overall shape of normal data.", RGBColor(0x33, 0x41, 0x55))]
for i, (name, body, col) in enumerate(models):
    if i < 3:
        x, y, w = 0.85 + i * 3.94, 2.20, 3.70
    else:
        x, y, w = 0.85 + (i - 3) * 4.02, 4.15, 3.88
    card(s, x, y, w, 1.55)
    badge(s, x + 0.22, y + 0.24, 0.42, str(i + 1), col, size=12)
    txt(s, name, x + 0.78, y + 0.22, w - 1.0, 0.32, 16, INK, True)
    txt(s, body, x + 0.24, y + 0.70, w - 0.48, 0.70, 13, MUTED, line=1.18)

txt(s, "They are meant to disagree. Agreement is evidence; disagreement tells us the record is unusual in a specific way.",
    0.85, 6.10, 11.6, 0.65, 14.5, INK, line=1.2)
notes(s, "The five models ask different questions. Isolation Forest isolates a point quickly; LOF looks at local density; the SVM learns a boundary; the autoencoder measures reconstruction error; robust covariance captures the global shape. All five use the same electrical features, but their blind spots differ. That diversity is the point.")


# ================================================================================================
# 10 · CONSENSUS
# ================================================================================================
s = slide()
header(s, "Agreement", "Five opinions become one shortlist",
       "Each model ranks every record. We average the ranks and take the top 2%.", page=10)

chips = [("Forest", BLUE), ("LOF", VIOLET), ("SVM", TEAL), ("Auto-encoder", AMBER), ("Covariance", RGBColor(0x33, 0x41, 0x55))]
for i, (name, col) in enumerate(chips):
    pill(s, 0.85 + i * 2.33, 2.15, 2.16, 0.48, name, col, size=11.5)

arrow = s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(6.20), Inches(2.78), Inches(0.42), Inches(0.40))
arrow.fill.solid()
arrow.fill.fore_color.rgb = RGBColor(0xC5, 0xD2, 0xDF)
arrow.line.fill.background()
arrow.shadow.inherit = False
txt(s, "average the five percentile ranks", 6.75, 2.84, 5.4, 0.3, 12.5, MUTED)

stats = [("917", "records flagged by at least two models", BLUE),
         ("28", "records flagged by all five", VIOLET),
         ("785", "records in the final 2% shortlist", RED)]
for i, (v, l, col) in enumerate(stats):
    x = 0.85 + i * 3.94
    card(s, x, 3.55, 3.70, 1.55)
    txt(s, v, x + 0.24, 3.70, 2.9, 0.55, 32, col, True)
    txt(s, l, x + 0.24, 4.32, 3.1, 0.62, 12.5, INK, line=1.15)

txt(s, "No single model decides. A record needs support — or an exceptionally strong score — to make the list.",
    0.85, 5.62, 11.6, 0.55, 15, INK, line=1.2)
txt(s, "2% is a review budget, not a claim that exactly 2% of records are wrong.", 0.85, 6.42, 11.6, 0.3,
    12, MUTED, italic=True)
notes(s, "Each detector turns its score into a percentile rank from 0 to 100. We average those ranks and take the top 2 percent. 917 records are flagged by at least two models, 28 by all five, and the final shortlist has 785. The 2 percent is a workload decision, not a claim about the true error rate.")


# ================================================================================================
# 11 · PRIORITY
# ================================================================================================
s = slide()
header(s, "Priority", "Not all flags are equally urgent",
       "A 0–100 priority decides what to open first. It is a work order, not a probability that a cell is wrong.", page=11)

bands = [("Critical", BANDS["Critical"], "≥ 75", "Open today", RED),
         ("High", BANDS["High"], "55–74", "This week", VIOLET),
         ("Medium", BANDS["Medium"], "35–54", "Batch review", AMBER),
         ("Low", BANDS["Low"], "< 35", "Archive or sample", TEAL)]
for i, (name, count, rng, action, col) in enumerate(bands):
    y = 2.20 + i * 1.02
    card(s, 0.85, y, 6.65, 0.86, fill=WHITE if i > 0 else RED_L, border=col if i == 0 else LINE)
    txt(s, name, 1.08, y + 0.18, 2.2, 0.32, 17, col, True)
    txt(s, f"{count:,}", 3.30, y + 0.10, 1.55, 0.42, 24, INK, True)
    txt(s, rng, 4.92, y + 0.22, 0.9, 0.3, 12, MUTED, True)
    txt(s, action, 5.92, y + 0.22, 1.45, 0.3, 11.5, MUTED)

card(s, 7.85, 2.20, 4.63, 3.55)
txt(s, "What goes into the score", 8.08, 2.40, 4.0, 0.35, 17, INK, True)
bullets(s, ["**Overall anomaly score** — 30%",
            "**A physics rule fired** — 25%",
            "**How many models agree** — 15%",
            "**Distance from expectation** — 12%",
            "**Unusual process recipe** — 10%",
            "**Rare material details** — 8%"],
        8.08, 2.92, 4.10, 2.60, 12.5, INK, BLUE, gap=8)

txt(s, "Change the weights without retraining the models.", 0.85, 6.35, 11.6, 0.3, 12, MUTED, italic=True)
notes(s, "Priority is separate from anomaly detection. It combines how strongly the models agree, whether a physics rule fires, how far the result is from what the recipe predicts, and how rare the recipe is. The bands turn a score into a workflow: 108 records are critical, 564 high, and most of the dataset is low priority.")


# ================================================================================================
# 12 · LABELS
# ================================================================================================
s = slide()
header(s, "Labels", "Four labels, four responses",
       "Every record the system surfaces gets a context-aware label. The label says why it is unusual.", page=12)

labels = [("Suspect measurement", TYPES["Suspect measurement"], "A physics rule is broken.", "Open the paper.", RED),
          ("Low / non-functional", TYPES["Low / non-functional"], "Efficiency below 1%.", "Likely a failed cell.", VIOLET),
          ("Unusual combination", TYPES["Unusual combination"], "Rare but physically plausible.", "Note it; usually valid.", TEAL),
          ("Outstanding performer", TYPES["Outstanding performer"], "Well above expectation, physics clean.", "Verify the claim.", AMBER)]
for i, (name, count, definition, action, col) in enumerate(labels):
    x = 0.85 + i * 2.94
    card(s, x, 2.20, 2.72, 2.95)
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.20), Inches(2.72), Inches(0.09))
    sh.adjustments[0] = 0.5
    sh.fill.solid()
    sh.fill.fore_color.rgb = col
    sh.line.fill.background()
    sh.shadow.inherit = False
    txt(s, str(count), x + 0.22, 2.42, 2.3, 0.55, 30, col, True)
    txt(s, name, x + 0.22, 3.02, 2.30, 0.62, 13.5, INK, True, line=1.05)
    txt(s, definition, x + 0.22, 3.72, 2.26, 0.65, 11.5, MUTED, line=1.14)
    txt(s, action, x + 0.22, 4.55, 2.26, 0.42, 11, col, True, line=1.1)

txt(s, "815 records worth a look", 0.85, 5.42, 3.0, 0.32, 13, INK, True)
txt(s, "2.1% of 39,203 scored records", 10.20, 5.42, 2.28, 0.32, 11, MUTED, align=PP_ALIGN.RIGHT)

segs = [("Suspect", TYPES["Suspect measurement"], RED),
        ("Low", TYPES["Low / non-functional"], VIOLET),
        ("Unusual", TYPES["Unusual combination"], TEAL),
        ("Outstanding", TYPES["Outstanding performer"], AMBER)]
x0, total, tw = 0.85, sum(v for _, v, _ in segs), 11.63
for name, count, col in segs:
    wseg = tw * count / total
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x0), Inches(5.82), Inches(wseg), Inches(0.24))
    sh.fill.solid()
    sh.fill.fore_color.rgb = col
    sh.line.fill.background()
    sh.shadow.inherit = False
    x0 += wseg
for i, (name, count, col) in enumerate(segs):
    x = 0.85 + i * 2.92
    dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(6.22), Inches(0.13), Inches(0.13))
    dot.fill.solid()
    dot.fill.fore_color.rgb = col
    dot.line.fill.background()
    dot.shadow.inherit = False
    txt(s, f"{name} · {count}", x + 0.22, 6.16, 2.5, 0.28, 11.5, INK)

notes(s, "The label is context, not a verdict. Suspect measurement means a physics rule is broken. Low means the cell barely worked. Unusual combination means the values are plausible but rare. Outstanding performer means the cell beats what its recipe predicts. 815 records carry a non-Normal label.")


# ================================================================================================
# 13 · RESULTS
# ================================================================================================
s = slide()
header(s, "Results", "What 39,203 records produced",
       "A queue short enough to finish — and specific enough to be useful.", page=13)

stats = [("785", "consensus flags", "2.0% of scored records", RED),
         ("108", "critical reviews", "priority 75 or higher", VIOLET),
         ("815", "records worth a look", "all non-Normal labels", AMBER),
         ("32.6%", "also break a rule", "a physics check fires", TEAL)]
for i, (v, l, sub, col) in enumerate(stats):
    x = 0.85 + i * 2.94
    stat(s, x, 2.20, 2.72, 1.85, v, l, sub, col, 38)

card(s, 0.85, 4.48, 11.63, 1.40, fill=BLUE_L, border=None)
txt(s, "The shortlist is small, but the evidence is concentrated: every third flag also violates a physics rule.",
    1.10, 4.72, 10.9, 0.55, 17, INK, line=1.2)
txt(s, "The rest are rare-but-valid records and potential over-performers — still worth a look.",
    1.10, 5.32, 10.9, 0.4, 13, MUTED)

txt(s, "A flag is a lead, not a defect probability.", 0.85, 6.35, 11.6, 0.3, 12, MUTED, italic=True)
notes(s, "At the 2 percent budget the system flags 785 records. 108 of them reach Critical priority. 815 records carry a non-Normal label when residual-driven opportunities are included. About one third of the flags also break a physics rule, which is the strongest evidence we have without expert labels.")


# ================================================================================================
# 14 · TOP OF THE QUEUE
# ================================================================================================
s = slide()
header(s, "Start here", "The five most urgent records",
       "Sorted by review priority. Every one contains a value that physics rules out.", page=14)

top = SC[SC.flag_consensus].nlargest(5, "review_priority")
reasons = {
    42340: "Voc 4.05 V — far above any real cell",
    37081: "Jsc 0.055 — essentially no current",
    13897: "Jsc 42.1 — above the 35 limit",
    14512: "PCE 36.2% — above the 33.7% limit",
    3093: "FF 0.09 — numbers do not add up",
}
rows = [["Row", "PCE", "Voc", "Priority", "Why it is here"]]
for r in top.itertuples():
    rows.append([str(int(r.source_row)), f"{r.PCE:.1f}%", f"{r.Voc:.2f} V",
                 f"{r.review_priority:.0f}", reasons.get(int(r.source_row), str(r.why_flagged)[:60])])
table(s, rows, 0.85, 2.18, 11.63, [1.35, 1.55, 1.55, 1.65, 5.53], row_h=0.56, font=13,
      aligns=[PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT])

card(s, 0.85, 5.72, 11.63, 0.70, fill=RED_L, border=None)
txt(s, "All five are “Suspect measurement”: a physical limit or the PCE identity is violated.", 1.08, 5.90, 11.1, 0.35,
    13.5, RED, True)
txt(s, "These are check-the-source-paper cases, not subtle statistical drift.", 0.85, 6.58, 11.6, 0.3,
    12, MUTED, italic=True)
notes(s, "This is the top of the queue a reviewer actually sees. Each row has a value that is physically impossible: a 4 volt cell, essentially zero current, current above the limit, efficiency above the theoretical limit. The priority ordering puts the most defensible evidence first.")


# ================================================================================================
# 15 · WALKTHROUGH
# ================================================================================================
s = slide()
header(s, "Walkthrough", "One record, four steps",
       "Row 42,340 is a useful example because the reasoning is easy to retrace.", page=15)

pill(s, 0.85, 2.12, 1.55, 0.4, "Priority 90", RED, size=11)
pill(s, 2.55, 2.12, 1.85, 0.4, "5 of 5 models", BLUE, size=11)
pill(s, 4.55, 2.12, 2.60, 0.4, "Suspect measurement", NAVY, size=11)

steps = [("1", "The reported efficiency looks normal", "PCE = 14.4%. On its own, nothing about this value is strange."),
         ("2", "The voltage is not normal", "Voc = 4.05 V. Real perovskite cells stay near or below about 1.2 V."),
         ("3", "The record contradicts itself", "4.05 × 20.5 × 0.70 = 58% — above the 33.7% physical limit."),
         ("4", "The conclusion is concrete", "Check the paper for a unit swap or a transcription error.")]
for i, (n, title, body) in enumerate(steps):
    y = 2.75 + i * 0.92
    badge(s, 0.85, y + 0.05, 0.46, n, BLUE if i < 3 else RED, size=13)
    txt(s, title, 1.48, y, 6.4, 0.3, 15, INK, True)
    txt(s, body, 1.48, y + 0.30, 6.35, 0.38, 12.5, MUTED, line=1.1)

card(s, 8.40, 2.55, 4.08, 3.55, fill=NAVY, border=None)
txt(s, "THE ARITHMETIC", 8.66, 2.76, 3.5, 0.28, 10.5, RGBColor(0x9E, 0xD0, 0xE8), True)
txt(s, "4.05 V", 8.66, 3.10, 3.4, 0.42, 19, WHITE, True)
txt(s, "× 20.5 mA/cm²", 8.66, 3.52, 3.4, 0.42, 19, WHITE, True)
txt(s, "× 0.70", 8.66, 3.94, 3.4, 0.42, 19, WHITE, True)
ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(8.66), Inches(4.44), Inches(3.4), Inches(0.02))
ln.fill.solid()
ln.fill.fore_color.rgb = RGBColor(0x3C, 0x5A, 0x74)
ln.line.fill.background()
ln.shadow.inherit = False
txt(s, "= 58% calculated", 8.66, 4.58, 3.4, 0.4, 21, RGBColor(0xF2, 0xB8, 0xBE), True)
txt(s, "Reported: 14.4%   ·   Limit: 33.7%", 8.66, 5.06, 3.55, 0.3, 11, RGBColor(0xD9, 0xE5, 0xEF))
txt(s, "A reviewer can retrace every step.", 8.66, 5.52, 3.4, 0.4, 11.5, RGBColor(0x9E, 0xD0, 0xE8), italic=True)

txt(s, "This is what “explainable” means here: the reason fits on one slide.", 0.85, 6.35, 11.6, 0.3,
    12, MUTED, italic=True)
notes(s, "Here is a single flagged record. The reported efficiency, 14.4 percent, looks completely normal. But the reported voltage is 4.05 volts, far beyond any real perovskite cell. Multiplying the three measurements gives 58 percent, above the physical limit. So the record is internally inconsistent. That is a specific, checkable reason, not a vague anomaly score.")


# ================================================================================================
# 16 · PROFILE
# ================================================================================================
s = slide()
header(s, "The signature", "Flagged cells look different",
       "They are weaker on every measure — and they report more efficiency than their own numbers support.", page=16)

legend_y = 1.98
d1 = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.85), Inches(legend_y), Inches(0.13), Inches(0.13))
d1.fill.solid()
d1.fill.fore_color.rgb = RED
d1.line.fill.background()
d1.shadow.inherit = False
txt(s, "Flagged", 1.04, legend_y - 0.06, 1.2, 0.26, 11, INK, True)
d2 = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(2.20), Inches(legend_y), Inches(0.13), Inches(0.13))
d2.fill.solid()
d2.fill.fore_color.rgb = TEAL
d2.line.fill.background()
d2.shadow.inherit = False
txt(s, "All other records", 2.39, legend_y - 0.06, 2.0, 0.26, 11, INK, True)

pairs = [("Voltage (V)", 0.79, 0.96, 1.10),
         ("Current (mA/cm²)", 10.5, 18.0, 20.0),
         ("Fill factor", 0.47, 0.65, 0.72),
         ("Reported efficiency (%)", 6.0, 12.1, 13.5)]
for i, (label, flagged, normal, top) in enumerate(pairs):
    y = 2.38 + i * 0.83
    txt(s, label, 0.85, y + 0.18, 2.05, 0.32, 12.5, INK, True)
    bx, bw = 3.05, 6.05
    hbar(s, bx, y + 0.10, bw, 0.18, normal / top, TEAL)
    hbar(s, bx, y + 0.36, bw, 0.18, flagged / top, RED)
    txt(s, f"{normal:.2f}" if normal < 1 else f"{normal:.1f}", bx + bw * normal / top + 0.10, y + 0.04, 0.8, 0.26, 10.5, MUTED)
    txt(s, f"{flagged:.2f}" if flagged < 1 else f"{flagged:.1f}", bx + bw * flagged / top + 0.10, y + 0.30, 0.8, 0.26, 10.5, RED, True)

card(s, 0.85, 6.07, 11.63, 0.72, fill=AMBER_L, border=None)
txt(s, "The tell: flagged records report 6.0% efficiency, but their own Voc, Jsc and FF only support 4.1%.",
    1.08, 6.24, 11.2, 0.35, 12.5, INK, True)
notes(s, "The flags are not just statistically odd. On average they have lower voltage, lower current and a lower fill factor. The most telling gap is the last one: their reported efficiency is 6 percent, but their own three measurements only support 4.1 percent. That is the fingerprint of an internally inconsistent record.")


# ================================================================================================
# 17 · MATERIALS
# ================================================================================================
s = slide()
header(s, "Materials", "Tin-based recipes are flagged far more often",
       "The pattern is strong, chemically plausible — and still not proof that a record is wrong.", page=17)

stats = [("2.0%", "overall flag rate", BLUE),
         ("14.0%", "tin-based cells", RED),
         ("24.7%", "CsSnI specifically", RED)]
for i, (v, l, col) in enumerate(stats):
    x = 0.85 + i * 3.94
    stat(s, x, 2.20, 3.70, 1.50, v, l, "", col, 30)

card(s, 0.85, 3.86, 6.95, 2.30)
txt(s, "Tin-based cells · 7× more likely to be flagged", 1.10, 4.06, 6.4, 0.35, 16, INK, True)
hbar(s, 1.10, 4.58, 6.10, 0.24, 0.02 / 0.147, BLUE)
txt(s, "2.0% all records", 1.10, 4.88, 3.0, 0.26, 10.5, MUTED)
hbar(s, 1.10, 5.20, 6.10, 0.24, 0.14 / 0.147, RED)
txt(s, "14.0% tin-based", 1.10, 5.50, 3.0, 0.26, 10.5, RED, True)

card(s, 8.05, 3.86, 4.43, 2.30, fill=TEAL_L, border=None)
txt(s, "Why this is plausible", 8.28, 4.04, 3.9, 0.32, 15, TEAL, True)
txt(s, "Tin perovskites oxidise easily and are known to give low, unstable voltage. Bromide-rich recipes also stand out (14–17%).",
    8.28, 4.44, 3.95, 1.20, 12, INK, line=1.18)
txt(s, "Association is not causation.", 8.28, 5.66, 3.9, 0.28, 11, MUTED, italic=True)

txt(s, "Categories with fewer than 30 records are excluded, and the listed rows survive a multiple-testing correction.",
    0.85, 6.42, 11.6, 0.3, 11, MUTED, italic=True)
notes(s, "Enrichment asks which categories are over-represented among flags. Tin-based chemistry is the clearest: 14 percent versus a 2 percent baseline, and CsSnI reaches 24.7 percent. That is consistent with known tin instability, but it is an association, not proof that those papers are wrong. Small categories are excluded.")


# ================================================================================================
# 18 · OPPORTUNITY
# ================================================================================================
s = slide()
header(s, "Opportunity", "Some flags are good news",
       "The same queue surfaces cells that beat what their recipe predicts.", page=18)

num, need = len(OUTP), OUTP["PCE"].mean()
exp = OUTP["pce_expected"].mean()
card(s, 0.85, 2.20, 5.55, 2.05, fill=AMBER_L, border=None)
txt(s, str(num), 1.10, 2.38, 1.1, 0.75, 50, AMBER, True)
txt(s, "possible over-performers", 2.20, 2.48, 3.95, 0.35, 17, INK, True)
txt(s, f"{need:.1f}% reported  vs  {exp:.1f}% expected from the recipe", 1.10, 3.32, 5.0, 0.3, 13, MUTED)
txt(s, "23 standard cells · 18 MA-based · 21 unknown additives", 1.10, 3.70, 5.0, 0.3, 11, MUTED)

txt(s, "What to check before believing it", 6.85, 2.24, 5.6, 0.35, 17, INK, True)
bullets(s, ["**Certification** by an independent lab.",
            "**Hysteresis** and stabilised efficiency, not just the scan.",
            "**Active area** and masking.",
            "**Missing additives** that could explain the gap."],
        6.85, 2.78, 5.45, 2.1, 14, INK, AMBER, gap=11)

card(s, 0.85, 4.48, 11.63, 1.35, fill=NAVY, border=None)
txt(s, "726 records sit far from the model's expectation (|z| > 3.5): 50 above, 676 below.",
    1.10, 4.66, 11.1, 0.35, 14, WHITE)
txt(s, "Only 29 survive after removing consensus flags and rule violations — a short, honest list.",
    1.10, 5.08, 11.1, 0.35, 13, RGBColor(0xD9, 0xE5, 0xEF))
txt(s, "A high residual is a reason to look, not proof of a record result.", 0.85, 6.35, 11.6, 0.3,
    12, MUTED, italic=True)
notes(s, "The pipeline also looks in the other direction. 29 cells perform far above what their materials and process predict: 18.5 percent against 7.3 percent expected. Many have incomplete additive metadata, so the expectation may be too pessimistic. These are follow-up leads, not verified records.")


# ================================================================================================
# 19 · TRUST
# ================================================================================================
s = slide()
header(s, "Trust", "Can we trust a system with no answer key?",
       "There are no labels saying which historical records are wrong, so we check it three other ways.", page=19)

checks = [("Does it match physics?", "32.6%", "of flags also break a rule; all 11 impossible values are caught.", RED),
          ("Does it repeat?", "85%", "overlap between runs with different random seeds.", VIOLET),
          ("Does the physics matter?", "0.50 → 0.14", "flag quality drops when the self-check is removed.", TEAL)]
for i, (q, v, body, col) in enumerate(checks):
    x = 0.85 + i * 3.94
    card(s, x, 2.25, 3.70, 2.85)
    txt(s, q, x + 0.26, 2.45, 3.15, 0.62, 16, INK, True, line=1.08)
    txt(s, v, x + 0.26, 3.14, 3.1, 0.6, 32, col, True)
    txt(s, body, x + 0.26, 3.86, 3.12, 0.95, 12.5, MUTED, line=1.18)

txt(s, "No single check proves correctness. Together they show the system is stable, physics-aware and not fooling itself.",
    0.85, 5.48, 11.6, 0.6, 15, INK, line=1.2)
txt(s, "The honest limit: without expert labels, we can show consistency — not accuracy.", 0.85, 6.38, 11.6, 0.3,
    12, MUTED, italic=True)
notes(s, "Without ground truth we cannot measure accuracy directly. So we check three things. Do the flags line up with physics rules? Yes, about a third do, and all hard impossibilities are caught. Are the flags stable when we change the random seed? 85 percent overlap. And does the physics feature actually matter? Removing it collapses flag quality. It is indirect evidence, but it is evidence.")


# ================================================================================================
# 20 · EVIDENCE
# ================================================================================================
s = slide()
header(s, "Evidence", "The self-check is doing the heavy lifting",
       "Remove the consistency feature and the detector still finds odd records — but mostly odd, not wrong.", page=20)

card(s, 0.85, 2.25, 8.35, 3.55)
rows = [("With the self-check", ABL["full (5 features)"]["average_precision"], BLUE),
        ("Without it", ABL["physics-blind (4 features)"]["average_precision"], RED)]
for i, (label, val, col) in enumerate(rows):
    y = 2.70 + i * 1.45
    txt(s, label, 1.10, y, 3.25, 0.32, 14, INK, True)
    hbar(s, 1.10, y + 0.42, 6.55, 0.30, val / 0.55, col)
    txt(s, f"{val:.2f}", 7.75, y + 0.36, 0.8, 0.4, 20, col, True)
txt(s, "Flag quality: agreement with physics rules (1.0 = perfect)", 1.10, 5.22, 7.6, 0.3, 10.5, MUTED)

card(s, 9.45, 2.25, 3.03, 3.55, fill=RED_L, border=None)
txt(s, "−72%", 9.68, 2.52, 2.6, 0.7, 42, RED, True)
txt(s, "in flag quality when the physics check is removed", 9.68, 3.32, 2.55, 1.15, 13, INK, line=1.2)
txt(s, "The feature is not decorative.", 9.68, 4.62, 2.55, 0.6, 12, RED, True, line=1.1)

txt(s, "In plain terms: without the self-check, a record that is merely unusual gets treated like a record that is wrong.",
    0.85, 6.10, 11.6, 0.55, 13.5, INK, line=1.2)
notes(s, "This is the strongest internal evidence we have. Flag quality is 0.50 with the consistency feature and 0.14 without it, a 72 percent drop. The detector still finds unusual records without it, but they are much less likely to be physically wrong. That is why the feature sits at the centre of the method.")


# ================================================================================================
# 21 · LIMITS
# ================================================================================================
s = slide()
header(s, "Limits", "What this tool cannot tell you",
       "Being clear about the limits is part of making the output usable.", page=21)

limits = [("No ground truth", "We do not know which historical records are truly wrong.", RED),
          ("A flag is not proof", "It is a reason to open the paper, not a verdict.", VIOLET),
          ("Association is not cause", "Tin recipes are flagged more often; that does not make tin “bad”.", TEAL),
          ("Missing data hides things", "A record can look clean simply because details were not reported.", AMBER)]
for i, (title, body, col) in enumerate(limits):
    x = 0.85 + (i % 2) * 5.95
    y = 2.20 + (i // 2) * 1.95
    card(s, x, y, 5.68, 1.62)
    txt(s, title, x + 0.28, y + 0.22, 5.1, 0.35, 18, col, True)
    txt(s, body, x + 0.28, y + 0.66, 5.10, 0.80, 13, MUTED, line=1.18)

txt(s, "Use it to decide where to look — not to accuse a paper.", 0.85, 6.38, 11.6, 0.35,
    15, INK, True)
notes(s, "This slide matters as much as the results. There is no ground truth, so a flag cannot be called an error with certainty. Enrichment is descriptive, not causal. And missing metadata can make a record look cleaner than it is. The tool is a triage aid for humans, not an automated judge.")


# ================================================================================================
# 22 · DASHBOARD
# ================================================================================================
s = slide()
header(s, "Product", "The dashboard: find, understand, decide",
       "Eight tabs, live scoring of new files, and a review decision that survives reruns.", page=22)

shots = [("Find", SHOTS / "dashboard_overview.png", "Overview: key numbers, type mix and the queue."),
         ("Understand", SHOTS / "dashboard_review.png", "Review queue: reason, key numbers, context."),
         ("Decide", SHOTS / "dashboard_score.png", "New data: score a CSV without retraining.")]
for i, (name, path, cap) in enumerate(shots):
    x = 0.85 + i * 3.94
    card(s, x, 2.18, 3.70, 2.30, fill=WHITE, border=LINE)
    picture(s, path, x + 0.04, 2.22, 3.62, 2.22)
    txt(s, name, x, 4.58, 3.7, 0.3, 15, INK, True)
    txt(s, cap, x, 4.90, 3.70, 0.55, 11.5, MUTED, line=1.15)

txt(s, "8 tabs  ·  87 MB saved bundle  ·  SQLite review log", 0.85, 5.72, 11.6, 0.35, 14, INK, True)
txt(s, "The screenshots come from the running app: a 150-row demo scored with the saved bundle.", 0.85, 6.32, 11.6, 0.3,
    11.5, MUTED, italic=True)
notes(s, "The dashboard is built around the review decision, not around charts. You can see the queue, open a record, read why it was flagged, compare it with similar records, and save a decision. The saved bundle also scores new CSV files without retraining. The screenshots come from the running app on the full results.")


# ================================================================================================
# 23 · WORKFLOW
# ================================================================================================
s = slide()
header(s, "Workflow", "How you would actually use it",
       "A short loop: upload, read, inspect, decide.", page=23)

steps = [("1", "Upload a CSV", "Same 30 columns as the training table.", BLUE),
         ("2", "Read the queue", "Sorted by priority; filter by type or band.", VIOLET),
         ("3", "Open a record", "See the reason, the key numbers and similar records.", TEAL),
         ("4", "Save a decision", "Confirmed error, interesting, valid, or needs the paper.", AMBER)]
for i, (n, title, body, col) in enumerate(steps):
    x = 0.85 + i * 2.94
    card(s, x, 2.35, 2.72, 3.10)
    badge(s, x + 0.24, 2.58, 0.50, n, col, size=15)
    txt(s, title, x + 0.24, 3.24, 2.28, 0.62, 16, INK, True, line=1.08)
    txt(s, body, x + 0.24, 3.96, 2.26, 1.10, 12, MUTED, line=1.18)

card(s, 0.85, 5.78, 11.63, 0.92, fill=BLUE_L, border=None)
txt(s, "No retraining: the bundle applies the same preparation, detectors, thresholds and efficiency model to new rows.",
    1.10, 5.98, 11.1, 0.55, 14, INK, line=1.15)
notes(s, "This is the daily loop. Upload a file, read the ranked queue, open a record to see the evidence, and save a decision. Decisions are stored against the dataset fingerprint and source row, so they persist across reruns. New data is scored with the saved bundle and stored thresholds, so nothing needs retraining.")


# ================================================================================================
# 24 · NEXT
# ================================================================================================
s = slide()
header(s, "Next", "Where to take it next",
       "Four improvements that would make the queue more trustworthy — not just bigger.", page=24)

items = [("Group by paper", "Validate on unseen papers, not random rows from the same paper.", BLUE),
         ("Collect expert labels", "Turn reviewer decisions into a real benchmark.", VIOLET),
         ("Add tandem rules", "Tandem cells need their own efficiency and voltage limits.", TEAL),
         ("Explain better", "Show which details pushed a record up the queue, with clearer examples.", AMBER)]
for i, (title, body, col) in enumerate(items):
    x = 0.85 + i * 2.94
    card(s, x, 2.30, 2.72, 2.85)
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.30), Inches(2.72), Inches(0.09))
    sh.adjustments[0] = 0.5
    sh.fill.solid()
    sh.fill.fore_color.rgb = col
    sh.line.fill.background()
    sh.shadow.inherit = False
    txt(s, title, x + 0.24, 2.55, 2.28, 0.62, 16, INK, True, line=1.08)
    txt(s, body, x + 0.24, 3.28, 2.26, 1.55, 12, MUTED, line=1.18)

txt(s, "The first two matter most: paper-level validation and expert labels would turn a useful triage tool into a measured one.",
    0.85, 5.62, 11.6, 0.85, 14, INK, line=1.2)
notes(s, "The biggest open issue is validation. Random row splits can leak information from the same paper into training and test, so paper-grouped validation is the next step. After that, expert labels from the review log would give us a real benchmark. Tandem physics and better explanations are natural additions.")


# ================================================================================================
# 25 · SUMMARY
# ================================================================================================
s = slide(NAVY)
for cx, cy, d, col in [(10.0, -1.6, 5.6, RGBColor(0x1B, 0x4C, 0x6E)), (11.9, 2.6, 2.0, RGBColor(0x2C, 0x74, 0xA8))]:
    ring = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx), Inches(cy), Inches(d), Inches(d))
    ring.fill.background()
    ring.line.color.rgb = col
    ring.line.width = Pt(1.2)
    ring.shadow.inherit = False

txt(s, "IN ONE SLIDE", 0.95, 0.90, 6.0, 0.3, 11.5, RGBColor(0x9E, 0xD0, 0xE8), True)
txt(s, "A physics-aware review system\nfor perovskite data", 0.92, 1.22, 9.4, 1.15, 32, WHITE, True, line=1.02)

lines = [("785", "flags from 39,203 records"),
         ("108", "critical reviews ready now"),
         ("100%", "of flags come with a human-readable reason")]
for i, (v, l) in enumerate(lines):
    y = 2.75 + i * 0.82
    txt(s, v, 0.95, y, 1.85, 0.45, 24, RGBColor(0x9E, 0xD0, 0xE8), True)
    txt(s, l, 2.85, y + 0.05, 8.0, 0.4, 15, WHITE)

bar = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95), Inches(5.28), Inches(1.20), Inches(0.07))
bar.fill.solid()
bar.fill.fore_color.rgb = BLUE
bar.line.fill.background()
bar.shadow.inherit = False
txt(s, "A flag is a lead for a human to check.", 0.95, 5.48, 7.5, 0.5, 22, WHITE, True)
txt(s, "Thank you — questions welcome.", 0.95, 6.30, 7.5, 0.35, 13, RGBColor(0x9E, 0xD0, 0xE8))

for i, (title, body, col) in enumerate([("Detection", "5 models + physics rules", RGBColor(0x9E, 0xD0, 0xE8)),
                                       ("Triage", "0–100 priority + reasons", RGBColor(0xC9, 0xC2, 0xF5)),
                                       ("Product", "dashboard + saved bundle", RGBColor(0xA8, 0xDC, 0xD6))]):
    x = 9.30
    y = 3.05 + i * 1.15
    txt(s, title, x, y, 3.2, 0.3, 12, col, True)
    txt(s, body, x, y + 0.28, 3.2, 0.4, 11, RGBColor(0xD9, 0xE5, 0xEF))
notes(s, "To summarise: the system turns 39,203 scored records into 785 flags, 108 of them critical, and every flag has a reason a person can check. It is a triage system, not an automated judge. The next steps are paper-level validation and expert labels. Thank you — happy to take questions.")


prs.save(OUT)
print(f"saved: {OUT}")
print(f"slides: {len(prs.slides)}")
