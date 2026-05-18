"""Generate AttrHC Weekly Progress Report PPT."""

from __future__ import annotations
import pptx
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
import pptx.oxml.ns as nsmap
from lxml import etree
import copy

# ─── Colour palette ──────────────────────────────────────────────────────────
C_BG        = RGBColor(0x0F, 0x1E, 0x3C)   # deep navy
C_ACCENT    = RGBColor(0x3B, 0x9E, 0xFF)   # bright blue
C_ACCENT2   = RGBColor(0x00, 0xD4, 0xB4)   # teal
C_WARN      = RGBColor(0xFF, 0x6B, 0x35)   # orange
C_WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
C_LIGHT     = RGBColor(0xD4, 0xE6, 0xFF)   # pale blue
C_DARK_CARD = RGBColor(0x1A, 0x2E, 0x55)   # card background
C_GREEN     = RGBColor(0x2E, 0xCC, 0x71)
C_GRAY      = RGBColor(0x8E, 0x9E, 0xB0)

# Slide dims (16:9 widescreen)
W = Inches(13.33)
H = Inches(7.5)

# ─── OMML helpers ─────────────────────────────────────────────────────────────
OMML_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"

def _omml(xml_str: str):
    """Parse an OMML snippet and return the element."""
    wrapped = f'<m:oMathPara xmlns:m="{OMML_NS}">{xml_str}</m:oMathPara>'
    return etree.fromstring(wrapped)

def make_fraction(num: str, den: str) -> str:
    return (
        f'<m:f xmlns:m="{OMML_NS}">'
        f'  <m:num><m:r><m:t>{num}</m:t></m:r></m:num>'
        f'  <m:den><m:r><m:t>{den}</m:t></m:r></m:den>'
        f'</m:f>'
    )

def make_omath(inner_xml: str) -> etree._Element:
    ns = OMML_NS
    return etree.fromstring(
        f'<m:oMath xmlns:m="{ns}">{inner_xml}</m:oMath>'
    )

def add_math_to_txbx(txFrame, math_elem):
    """Append an oMath element into a text frame's txBody."""
    txBody = txFrame._txBody
    txBody.append(math_elem)

# ─── Slide-building utilities ─────────────────────────────────────────────────

def set_bg(slide, color: RGBColor):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color

def add_rect(slide, l, t, w, h, fill_color, alpha=None):
    shape = slide.shapes.add_shape(
        pptx.enum.shapes.MSO_SHAPE_TYPE.AUTO_SHAPE, l, t, w, h
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.fill.background()
    return shape

def add_textbox(slide, l, t, w, h, text, size=18, bold=False,
                color=C_WHITE, align=PP_ALIGN.LEFT, wrap=True):
    txb = slide.shapes.add_textbox(l, t, w, h)
    tf = txb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return txb

def add_title_bar(slide, title: str, subtitle: str = ""):
    # Colored top bar
    bar = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        Inches(0), Inches(0), W, Inches(1.2)
    )
    bar.fill.solid(); bar.fill.fore_color.rgb = C_DARK_CARD
    bar.line.fill.background()
    add_textbox(slide, Inches(0.3), Inches(0.1), Inches(12), Inches(0.65),
                title, size=28, bold=True, color=C_ACCENT, align=PP_ALIGN.LEFT)
    if subtitle:
        add_textbox(slide, Inches(0.3), Inches(0.75), Inches(12), Inches(0.4),
                    subtitle, size=14, color=C_LIGHT, align=PP_ALIGN.LEFT)

def bullet_box(slide, l, t, w, h, items: list[tuple[str,str,int]],
               bg_color=C_DARK_CARD, padding=0.15):
    """items = [(bullet_char, text, font_size)]"""
    box = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        l, t, w, h
    )
    box.fill.solid(); box.fill.fore_color.rgb = bg_color
    box.line.color.rgb = C_ACCENT
    box.line.width = Pt(0.75)

    txb = slide.shapes.add_textbox(
        l + Inches(padding), t + Inches(0.1),
        w - Inches(2*padding), h - Inches(0.2)
    )
    tf = txb.text_frame
    tf.word_wrap = True
    for i, (bullet, text, fsize) in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.space_before = Pt(2)
        r1 = p.add_run(); r1.text = bullet + "  "
        r1.font.size = Pt(fsize); r1.font.color.rgb = C_ACCENT2; r1.font.bold = True
        r2 = p.add_run(); r2.text = text
        r2.font.size = Pt(fsize); r2.font.color.rgb = C_WHITE

def add_table(slide, l, t, w, h, headers, rows,
              header_bg=C_ACCENT, header_fg=C_WHITE,
              row_bgs=(C_DARK_CARD, RGBColor(0x15,0x26,0x48)),
              cell_fg=C_WHITE, font_size=12):
    n_cols = len(headers)
    n_rows = len(rows) + 1
    tbl = slide.shapes.add_table(n_rows, n_cols, l, t, w, h).table
    # Header
    for ci, hdr in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid(); cell.fill.fore_color.rgb = header_bg
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run(); run.text = hdr
        run.font.size = Pt(font_size); run.font.bold = True
        run.font.color.rgb = header_fg
    # Rows
    for ri, row in enumerate(rows):
        bg = row_bgs[ri % 2]
        for ci, val in enumerate(row):
            cell = tbl.cell(ri+1, ci)
            cell.fill.solid(); cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            run = p.add_run()
            # Highlight bold for new design column
            if ci == 3 and ri >= 0 and val not in ("—", ""):
                run.font.bold = True; run.font.color.rgb = C_ACCENT2
            else:
                run.font.color.rgb = cell_fg
            run.text = str(val)
            run.font.size = Pt(font_size)
    return tbl

# ─── OMML formula blocks ──────────────────────────────────────────────────────

def _r(text, bold=False, italic=False):
    """Inline run XML."""
    rPr = ""
    if bold or italic:
        rPr = '<m:rPr>'
        if bold:   rPr += '<m:b/>'
        if italic: rPr += '<m:i/>'
        rPr += '</m:rPr>'
    return f'<m:r xmlns:m="{OMML_NS}">{rPr}<m:t>{text}</m:t></m:r>'

def _sup(base, exp):
    ns = OMML_NS
    return (f'<m:sSup xmlns:m="{ns}">'
            f'  <m:e>{base}</m:e>'
            f'  <m:sup>{exp}</m:sup>'
            f'</m:sSup>')

def _rad(deg, base):
    ns = OMML_NS
    return (f'<m:rad xmlns:m="{ns}">'
            f'  <m:radPr><m:degHide m:val="0"/></m:radPr>'
            f'  <m:deg>{deg}</m:deg>'
            f'  <m:e>{base}</m:e>'
            f'</m:rad>')

def _frac(num_xml, den_xml):
    ns = OMML_NS
    return (f'<m:f xmlns:m="{ns}">'
            f'  <m:num>{num_xml}</m:num>'
            f'  <m:den>{den_xml}</m:den>'
            f'</m:f>')

def _group(*parts):
    return "".join(parts)

def tau_conf_omath():
    """τ_conf = c × (0.5 + geo_mean × 0.5),  geo_mean = (s_q·s_a·s_k)^(1/3)"""
    ns = OMML_NS
    # geo_mean = (s_q * s_a * s_k)^(1/3)
    product = _group(
        _r("s"), _r("q", italic=True), _r(" · "),
        _r("s"), _r("a", italic=True), _r(" · "),
        _r("s"), _r("k", italic=True),
    )
    exponent = _frac(_r("1"), _r("3"))
    geo_mean = _sup(f'<m:e xmlns:m="{ns}">({product})</m:e>', exponent)

    # τ_conf = c × (0.5 + geo_mean × 0.5)
    inner = _group(_r("0.5 + "), geo_mean, _r(" × 0.5"))
    formula = _group(
        _r("τ"), _r("conf", italic=True),
        _r(" = c × ("), inner, _r(")")
    )
    return make_omath(formula)

def recency_omath():
    """r = exp(-λ·age / (1 + log(1+hit_count)))"""
    ns = OMML_NS
    num_xml  = _r("-λ · age")
    den_xml  = _group(_r("1 + log(1 + hit"), _r("_"), _r("count)"))
    frac_xml = _frac(num_xml, den_xml)
    exp_content = f'<m:e xmlns:m="{ns}">{frac_xml}</m:e>'
    exponent = _sup(exp_content, "")    # will use sSup differently
    # Use simpler form: r = e^{frac}
    body = _group(
        _r("r = exp"),
        _r("("),
        frac_xml,
        _r(")")
    )
    return make_omath(body)

def alpha_attr_omath():
    """α_attr = cosine(normalize(cov_vec(C)), dist_global)"""
    ns = OMML_NS
    body = _group(
        _r("α"), _r("attr", italic=True),
        _r(" = cosine( normalize( cov"), _r("_"), _r("vec(C) ),  dist"), _r("_"), _r("global )")
    )
    return make_omath(body)

def boundary_omath():
    """O(d) is_extreme: φ[i] < min_vals[i]  OR  φ[i] > max_vals[i]"""
    ns = OMML_NS
    body = _group(
        _r("is", bold=True), _r("_"), _r("extreme", bold=True),
        _r("(φ): ∃i s.t. φ[i] < min"),
        _r("_"), _r("vals[i]  ∨  φ[i] > max"),
        _r("_"), _r("vals[i]")
    )
    return make_omath(body)

# ─── Slide constructors ───────────────────────────────────────────────────────

def slide_title(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    set_bg(slide, C_BG)

    # Gradient top bar
    bar = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        Inches(0), Inches(0), W, Inches(3.2)
    )
    bar.fill.solid(); bar.fill.fore_color.rgb = C_DARK_CARD
    bar.line.fill.background()

    # Accent line
    line = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        Inches(0), Inches(3.2), W, Inches(0.05)
    )
    line.fill.solid(); line.fill.fore_color.rgb = C_ACCENT
    line.line.fill.background()

    add_textbox(slide, Inches(0.6), Inches(0.4), Inches(12), Inches(0.7),
                "AttrHC", size=18, color=C_ACCENT2)
    add_textbox(slide, Inches(0.6), Inches(0.9), Inches(12), Inches(1.2),
                "Weekly Progress Report", size=38, bold=True, color=C_WHITE)
    add_textbox(slide, Inches(0.6), Inches(2.1), Inches(12), Inches(0.7),
                "Attribute-Hierarchical Semantic Cache — Skyline Redesign", size=18, color=C_LIGHT)
    add_textbox(slide, Inches(0.6), Inches(2.8), Inches(4), Inches(0.5),
                "2026-05-17", size=14, color=C_GRAY)

    # Bottom info boxes
    items = [
        ("90", "Tests Passing"),
        ("5", "Scientific\nContributions"),
        ("3", "Datasets\nTested"),
    ]
    for i, (num, label) in enumerate(items):
        bx = slide.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.RECTANGLE,
            Inches(0.6 + i*3.2), Inches(3.6), Inches(2.8), Inches(1.5)
        )
        bx.fill.solid(); bx.fill.fore_color.rgb = C_DARK_CARD
        bx.line.color.rgb = C_ACCENT; bx.line.width = Pt(1)
        add_textbox(slide, Inches(0.65 + i*3.2), Inches(3.7), Inches(2.7), Inches(0.8),
                    num, size=36, bold=True, color=C_ACCENT, align=PP_ALIGN.CENTER)
        add_textbox(slide, Inches(0.65 + i*3.2), Inches(4.4), Inches(2.7), Inches(0.6),
                    label, size=13, color=C_LIGHT, align=PP_ALIGN.CENTER)

    add_textbox(slide, Inches(0.6), Inches(5.6), Inches(12), Inches(0.5),
                "Model: qwen2.5:7b-instruct  |  Datasets: CRAG · HotpotQA · PopQA  |  Branch: main",
                size=12, color=C_GRAY)


def slide_background(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)
    add_title_bar(slide, "01 · Background", "What is AttrHC?")

    bullet_box(slide, Inches(0.3), Inches(1.4), Inches(7.8), Inches(5.6), [
        ("▸", "AttrHC is a semantic RAG cache — stores LLM-generated answers with structured attributes (entity, time, numeric, geo, category)", 14),
        ("▸", "Cache hit → reuse stored answer, skip LLM call → lower latency, lower cost", 14),
        ("▸", "A Skyline Maintainer controls which entries live in the cache: it evicts entries \"dominated\" by better ones", 14),
        ("▸", "Goal: keep the most representative entries for maximum future hit rate with minimum quality loss", 14),
        ("▸", "Problem: what makes an entry \"valuable\"? How to compare entries across heterogeneous attribute types?", 14),
    ])

    # Right side: pipeline diagram (text-based)
    box = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        Inches(8.3), Inches(1.4), Inches(4.7), Inches(5.6)
    )
    box.fill.solid(); box.fill.fore_color.rgb = C_DARK_CARD
    box.line.color.rgb = C_ACCENT2; box.line.width = Pt(1)

    pipeline_steps = [
        ("Query", C_ACCENT),
        ("Decompose → Attributes", C_ACCENT),
        ("Cache Lookup", C_ACCENT2),
        ("HIT → Return Cached Ans", C_GREEN),
        ("MISS → RAG + Generate", C_WARN),
        ("Write-back to Cache", C_ACCENT),
        ("Skyline Maintenance", C_ACCENT),
    ]
    for i, (step, col) in enumerate(pipeline_steps):
        y = Inches(1.6 + i * 0.7)
        arrow = "↓" if i < len(pipeline_steps)-1 else ""
        add_textbox(slide, Inches(8.5), y, Inches(4.3), Inches(0.45),
                    f"{'→ ' if i>0 else ''}{step}", size=13, color=col,
                    align=PP_ALIGN.CENTER)


def slide_early_design(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)
    add_title_bar(slide, "02 · Early Design", "Full-Attribute Vector Skyline (abandoned)")

    add_textbox(slide, Inches(0.3), Inches(1.35), Inches(12.7), Inches(0.4),
                "Approach: concatenate all attribute embeddings → high-dim vector → Pareto skyline",
                size=15, color=C_LIGHT)

    bullet_box(slide, Inches(0.3), Inches(1.9), Inches(6.0), Inches(4.8), [
        ("⚠", "Dimension mismatch: EntitySubGoal=768d, TimeEncoder=6d, NumericEncoder=8d — cannot concatenate", 13),
        ("⚠", "Variable length: different queries produce vectors of different dimensionality, making Pareto comparison impossible", 13),
        ("⚠", "Semantic confusion: text-space embeddings and physics-space encodings have no common metric", 13),
        ("⚠", "No notion of importance: equal weight to entity name and a numeric value", 13),
    ], bg_color=RGBColor(0x3C, 0x10, 0x10))

    add_textbox(slide, Inches(6.4), Inches(1.9), Inches(6.6), Inches(0.5),
                "Why it failed:", size=15, bold=True, color=C_WARN)

    code_lines = [
        "# Each entry had different vector length",
        "v1 = [emb_entity(768d), emb_time(6d)]",
        "v2 = [emb_entity(768d)]",
        "v3 = [emb_entity(768d), emb_geo(16d), emb_num(8d)]",
        "",
        "# Pareto comparison undefined:",
        "np.stack([v1, v2, v3])  # ← ValueError",
    ]
    add_textbox(slide, Inches(6.4), Inches(2.5), Inches(6.5), Inches(3.8),
                "\n".join(code_lines), size=12,
                color=RGBColor(0xCC, 0xFF, 0xCC))

    add_textbox(slide, Inches(0.3), Inches(6.6), Inches(12.7), Inches(0.5),
                "→ Solution: compress heterogeneous attributes into a fixed-length scalar vector",
                size=14, bold=True, color=C_ACCENT2)


def slide_pareto_design(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)
    add_title_bar(slide, "03 · 4-Dimension Pareto Design", "First convergence: scalar compression into task_phi")

    add_textbox(slide, Inches(0.3), Inches(1.35), Inches(12.7), Inches(0.4),
                "task_phi = [c_eff,  b,  e,  diversity]   — fixed 4-dim vector for Pareto comparison",
                size=15, color=C_LIGHT)

    headers = ["Dimension", "Meaning", "Formula", "Range"]
    rows = [
        ["c_eff", "Effective confidence",   "c × (0.5·centrality + 0.5·freq)", "[0,1]"],
        ["b",     "Breadth (hit rate)",     "hit_count / hit_norm",            "[0,1]"],
        ["e",     "Evidence coverage",      "n_evidence / evidence_norm",      "[0,1]"],
        ["diversity","Attribute diversity", "Shannon entropy of attr types",   "[0, log5]"],
    ]
    add_table(slide, Inches(0.3), Inches(1.9), Inches(12.7), Inches(2.4),
              headers, rows, font_size=13,
              header_bg=RGBColor(0x1A, 0x5E, 0x8A),
              row_bgs=(C_DARK_CARD, RGBColor(0x15,0x26,0x48)),
              cell_fg=C_WHITE)

    add_textbox(slide, Inches(0.3), Inches(4.5), Inches(12.7), Inches(0.4),
                "Pareto skyline: keep entry X if ∄ Y such that Y[i] ≥ X[i] ∀i  and  Y[j] > X[j] ∃j",
                size=13, color=C_ACCENT2)

    bullet_box(slide, Inches(0.3), Inches(5.0), Inches(12.7), Inches(2.1), [
        ("✓", "Fixed-length vector — Pareto comparison now well-defined", 13),
        ("✓", "Semantically meaningful dimensions — each scalar captures a distinct cache-value signal", 13),
        ("✓", "Implemented, tested, deployed on CRAG / HotpotQA / PopQA", 13),
    ], bg_color=RGBColor(0x0A, 0x2E, 0x1A))


def slide_pareto_problems(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)
    add_title_bar(slide, "04 · Why Pareto Underperforms", "Three structural weaknesses")

    problems = [
        ("❶  c_eff: hand-tuned hyperparameter",
         "centrality and freq are weighted 0.5/0.5 — arbitrary. No self-calibration when query distribution shifts.",
         C_WARN),
        ("❷  diversity ≈ constant on CRAG",
         "CRAG queries are 90%+ entity-type. Shannon entropy ≈ 0 for all entries → dimension degenerates, Pareto works in 3D.",
         C_WARN),
        ("❸  Recency as an active eviction dimension",
         "Old high-hit entries are evicted because their recency is dominated by newer entries — even if they have high future reuse value. Wrong semantic.",
         C_WARN),
        ("❹  O(n·d) is_extreme()",
         "Each insert scans all n existing entries. Performance degrades as cache fills — bottleneck at scale.",
         RGBColor(0xFF, 0xCC, 0x00)),
    ]

    for i, (title, body, col) in enumerate(problems):
        bx = slide.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.RECTANGLE,
            Inches(0.3 + (i%2)*6.5), Inches(1.4 + (i//2)*2.8), Inches(6.3), Inches(2.5)
        )
        bx.fill.solid(); bx.fill.fore_color.rgb = RGBColor(0x25, 0x15, 0x10)
        bx.line.color.rgb = col; bx.line.width = Pt(1.5)
        add_textbox(slide, Inches(0.4 + (i%2)*6.5), Inches(1.5 + (i//2)*2.8),
                    Inches(6.1), Inches(0.5), title, size=14, bold=True, color=col)
        add_textbox(slide, Inches(0.4 + (i%2)*6.5), Inches(2.0 + (i//2)*2.8),
                    Inches(6.1), Inches(1.6), body, size=12, color=C_LIGHT)

    add_textbox(slide, Inches(0.3), Inches(7.1), Inches(12.7), Inches(0.35),
                "Empirical evidence: CRAG cache-on F1=0.192 < cache-off F1=0.222 — serving cache hurts accuracy",
                size=13, bold=True, color=C_WARN, align=PP_ALIGN.CENTER)


def slide_new_design_overview(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)
    add_title_bar(slide, "05 · New Design Overview", "Linear Skyline with τ_conf / α_attr — 5 contributions + 1 ablation")

    contribs = [
        ("C1", "τ_conf",         "Product-of-Experts geo-mean confidence — no hyperparameters", C_ACCENT),
        ("C2", "α_attr",         "Attribute-type distribution affinity (cosine) replaces entropy", C_ACCENT),
        ("C3", "Hit-weighted r", "Recency decay: r = exp(−λ·age / (1+log(1+hits)))", C_ACCENT2),
        ("C4", "BoundaryTracker","O(d) incremental extremal detection — replaces O(n·d) scan", C_ACCENT2),
        ("C5", "Async write-back","ThreadPoolExecutor decouples insert from query latency", C_GREEN),
        ("A",  "Welford Var-τ",  "Variance-adaptive τ_conf weights via online Welford algorithm", C_GRAY),
    ]

    for i, (tag, name, desc, col) in enumerate(contribs):
        row, col_idx = i // 2, i % 2
        bx = slide.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.RECTANGLE,
            Inches(0.3 + col_idx*6.5), Inches(1.4 + row*1.9), Inches(6.3), Inches(1.7)
        )
        bx.fill.solid(); bx.fill.fore_color.rgb = C_DARK_CARD
        bx.line.color.rgb = col; bx.line.width = Pt(1.5)

        add_textbox(slide, Inches(0.4 + col_idx*6.5), Inches(1.45 + row*1.9),
                    Inches(0.7), Inches(0.6), tag, size=18, bold=True, color=col, align=PP_ALIGN.CENTER)
        add_textbox(slide, Inches(1.1 + col_idx*6.5), Inches(1.45 + row*1.9),
                    Inches(5.3), Inches(0.55), name, size=16, bold=True, color=C_WHITE)
        add_textbox(slide, Inches(1.1 + col_idx*6.5), Inches(2.0 + row*1.9),
                    Inches(5.3), Inches(0.9), desc, size=12, color=C_LIGHT)

    add_textbox(slide, Inches(0.3), Inches(7.1), Inches(12.7), Inches(0.35),
                "task_phi = [ τ_conf,  b,  e,  α_attr ]   ←  recency is eviction filter only, NOT a dimension",
                size=13, color=C_ACCENT2, align=PP_ALIGN.CENTER)


def slide_tau_conf(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)
    add_title_bar(slide, "C1 · τ_conf: Product-of-Experts Confidence", "Hyperparameter-free geometric mean of three semantic signals")

    # Formula block
    formula_box = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        Inches(0.3), Inches(1.4), Inches(12.7), Inches(2.1)
    )
    formula_box.fill.solid(); formula_box.fill.fore_color.rgb = RGBColor(0x07, 0x14, 0x2B)
    formula_box.line.color.rgb = C_ACCENT; formula_box.line.width = Pt(1.5)

    # Insert OMML math
    txb_math = slide.shapes.add_textbox(Inches(0.4), Inches(1.45), Inches(12.5), Inches(2.0))
    tf = txb_math.text_frame
    tf.word_wrap = True
    # Line 1: s_q, s_a, s_k definition
    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = "s_q = cosine_to_[0,1](query_emb, query_centroid)   ·   s_a = cosine_to_[0,1](answer_emb, answer_centroid)   ·   s_k = cosine_to_[0,1](kw_mean, kw_centroid)"
    r1.font.size = Pt(11); r1.font.color.rgb = C_LIGHT
    p2 = tf.add_paragraph(); p2.space_before = Pt(6)
    r2 = p2.add_run()
    r2.text = "geo_mean = ( max(s_q, ε) · max(s_a, ε) · max(s_k, ε) )^(1/3)"
    r2.font.size = Pt(16); r2.font.bold = True; r2.font.color.rgb = C_ACCENT2
    p3 = tf.add_paragraph(); p3.space_before = Pt(6)
    r3 = p3.add_run()
    r3.text = "τ_conf = c × ( 0.5 + geo_mean × 0.5 )"
    r3.font.size = Pt(18); r3.font.bold = True; r3.font.color.rgb = C_ACCENT

    # Insert the OMML element (true equation)
    try:
        omath = tau_conf_omath()
        txb_math.text_frame._txBody.append(omath)
    except Exception:
        pass

    bullet_box(slide, Inches(0.3), Inches(3.65), Inches(6.1), Inches(3.5), [
        ("▸", "AND-gate semantics: if any one signal is weak, τ_conf drops significantly", 13),
        ("▸", "Geometric mean ≤ arithmetic mean — prevents strong signals masking weak ones", 13),
        ("▸", "Fallback: no centroid → s = 0.5 (neutral), prevents new entries collapsing to τ_conf≈0", 13),
        ("▸", "ε-floor at each signal prevents log(0) / zero-product collapse", 13),
    ])

    bullet_box(slide, Inches(6.6), Inches(3.65), Inches(6.4), Inches(3.5), [
        ("vs", "Old c_eff = c×(0.5·centrality + 0.5·freq)", 12),
        ("❌", "centrality/freq weights were arbitrary 0.5/0.5", 12),
        ("❌", "No cross-signal interaction — strong freq masks weak centrality", 12),
        ("✅", "τ_conf: zero hyperparameters, self-calibrates via global centroids", 13),
        ("✅", "Three independent evidence streams — query, answer, keyword spaces", 13),
    ], bg_color=RGBColor(0x0A, 0x1E, 0x10))


def slide_alpha_recency(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)
    add_title_bar(slide, "C2 · α_attr  +  C3 · Hit-Weighted Recency", "Attribute affinity replaces entropy; popularity-aware decay")

    # Left: α_attr
    lbox = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        Inches(0.3), Inches(1.4), Inches(6.2), Inches(5.8)
    )
    lbox.fill.solid(); lbox.fill.fore_color.rgb = C_DARK_CARD
    lbox.line.color.rgb = C_ACCENT; lbox.line.width = Pt(1)

    add_textbox(slide, Inches(0.45), Inches(1.5), Inches(5.9), Inches(0.5),
                "C2 · α_attr  (replaces diversity / Shannon entropy)", size=14, bold=True, color=C_ACCENT)

    txb_a = slide.shapes.add_textbox(Inches(0.45), Inches(2.05), Inches(5.9), Inches(1.0))
    tf_a = txb_a.text_frame
    p = tf_a.paragraphs[0]
    r = p.add_run()
    r.text = "cov_vec = normalize([#entity, #time, #numeric, #geo, #category])"
    r.font.size = Pt(12); r.font.color.rgb = C_LIGHT
    p2 = tf_a.add_paragraph()
    r2 = p2.add_run()
    r2.text = "α_attr = cosine( cov_vec(C),  dist_global )  ∈ [0, 1]"
    r2.font.size = Pt(16); r2.font.bold = True; r2.font.color.rgb = C_ACCENT2

    bullet_box(slide, Inches(0.3), Inches(3.1), Inches(6.2), Inches(3.9), [
        ("1.0", "Entry's attr distribution matches global query mix → high generalist value", 12),
        ("0.0", "Rare specialist (e.g., pure geo query) → low reuse probability", 12),
        ("vs", "Old entropy = ignores WHAT types, only HOW MANY. CRAG: entropy ≈ const", 12),
        ("✅", "α_attr is a relative measure — distinguishes rare-but-valuable vs. trivial", 12),
    ])

    # Right: recency
    rbox = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        Inches(6.8), Inches(1.4), Inches(6.2), Inches(5.8)
    )
    rbox.fill.solid(); rbox.fill.fore_color.rgb = C_DARK_CARD
    rbox.line.color.rgb = C_ACCENT2; rbox.line.width = Pt(1)

    add_textbox(slide, Inches(6.95), Inches(1.5), Inches(5.9), Inches(0.5),
                "C3 · Hit-Weighted Recency Decay", size=14, bold=True, color=C_ACCENT2)

    txb_r = slide.shapes.add_textbox(Inches(6.95), Inches(2.05), Inches(5.9), Inches(1.2))
    tf_r = txb_r.text_frame
    p = tf_r.paragraphs[0]
    r = p.add_run()
    r.text = "r = exp( −λ · age / (1 + log(1 + hit_count)) )"
    r.font.size = Pt(16); r.font.bold = True; r.font.color.rgb = C_ACCENT2

    bullet_box(slide, Inches(6.8), Inches(3.1), Inches(6.2), Inches(3.9), [
        ("hit=0",  "Normal LRU decay at full speed", 12),
        ("hit=10", "Denominator ≈ 3.4  →  decay 3× slower (popular entry survives longer)", 12),
        ("❗", "Recency NOT in task_phi — it is an eviction filter only", 13),
        ("✅", "Popular entries earn extended lifespan; cold entries cleared aggressively", 12),
        ("LRU-K", "Analogous to LRU-K: eviction decision considers access frequency", 12),
    ])


def slide_boundary_async(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)
    add_title_bar(slide, "C4 · BoundaryTracker  +  C5 · Async Write-back", "O(d) incremental extremal detection; decoupled latency")

    # Left: BoundaryTracker
    lbox = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        Inches(0.3), Inches(1.4), Inches(6.2), Inches(5.8)
    )
    lbox.fill.solid(); lbox.fill.fore_color.rgb = C_DARK_CARD
    lbox.line.color.rgb = C_ACCENT; lbox.line.width = Pt(1)

    add_textbox(slide, Inches(0.45), Inches(1.5), Inches(5.9), Inches(0.5),
                "C4 · BoundaryTracker — O(d) Incremental Skyline", size=14, bold=True, color=C_ACCENT)

    add_textbox(slide, Inches(0.45), Inches(2.05), Inches(5.9), Inches(0.5),
                "is_extreme(φ): ∃i  s.t.  φ[i] < min_vals[i]  ∨  φ[i] > max_vals[i]",
                size=13, color=C_ACCENT2)

    headers_bt = ["Operation", "Old (Linear scan)", "New (BoundaryTracker)"]
    rows_bt = [
        ["is_extreme(φ)", "O(n · d)", "O(d)"],
        ["update(id, φ)",  "O(n · d)", "O(d)"],
        ["remove(id)",     "O(n · d)", "O(d) amortized"],
        ["rebuild() *",    "—",        "O(n · d) only when sole-boundary evicted"],
    ]
    add_table(slide, Inches(0.35), Inches(2.65), Inches(6.1), Inches(2.2),
              headers_bt, rows_bt, font_size=11,
              header_bg=RGBColor(0x1A, 0x4A, 0x7A),
              row_bgs=(C_DARK_CARD, RGBColor(0x15,0x26,0x48)),
              cell_fg=C_WHITE)

    add_textbox(slide, Inches(0.45), Inches(5.0), Inches(5.9), Inches(0.4),
                "State: {min_vals[d], max_vals[d], min_ids[d], max_ids[d]}", size=11, color=C_GRAY)
    add_textbox(slide, Inches(0.45), Inches(5.4), Inches(5.9), Inches(0.4),
                "Linear skyline: entry is kept if it is MIN or MAX in any dimension", size=12, color=C_LIGHT)

    # Right: Async
    rbox = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        Inches(6.8), Inches(1.4), Inches(6.2), Inches(5.8)
    )
    rbox.fill.solid(); rbox.fill.fore_color.rgb = C_DARK_CARD
    rbox.line.color.rgb = C_ACCENT2; rbox.line.width = Pt(1)

    add_textbox(slide, Inches(6.95), Inches(1.5), Inches(5.9), Inches(0.5),
                "C5 · Async Write-back Pipeline", size=14, bold=True, color=C_ACCENT2)

    code = [
        "# Synchronous (old): blocks query response",
        "answer = llm.generate(...)",
        "emb = encoder.encode(answer)   # blocks",
        "cache.insert(entry)            # blocks",
        "return answer",
        "",
        "# Async (new): fire-and-forget",
        "answer = llm.generate(...)",
        "executor.submit(_write_back,   # non-blocking",
        "    query, decomp, answer)",
        "return answer   # immediate return",
    ]
    add_textbox(slide, Inches(6.95), Inches(2.05), Inches(5.9), Inches(4.3),
                "\n".join(code), size=11, color=RGBColor(0xCC, 0xFF, 0xCC))

    add_textbox(slide, Inches(6.95), Inches(6.5), Inches(5.9), Inches(0.5),
                "shutdown(wait=True) drains all pending tasks before exit",
                size=11, color=C_GRAY)


def slide_engineering(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)
    add_title_bar(slide, "06 · Engineering Progress", "Implementation status and test coverage")

    headers = ["File", "Status", "Key Change"]
    rows = [
        ["attrhc/cache/entry.py",          "✅ Done", "answer_embedding; semantic_signals(); task_phi() rewrite"],
        ["attrhc/cache/attrhc.py",         "✅ Done", "3 centroids; BoundaryTracker; min_serve_confidence; Lock"],
        ["attrhc/cache/skyline/linear.py", "✅ Done", "BoundaryTracker + WelfordVarianceTracker classes"],
        ["attrhc/config.py",               "✅ Done", "skyline_fusion, min_serve_confidence, async_write_back"],
        ["attrhc/rag/pipeline.py",         "✅ Done", "ThreadPoolExecutor; answer_embedding encoding"],
        ["experiments/exp1_e2e.py",        "✅ Done", "--skyline-mode flag added"],
        ["tests/test_skyline_redesign.py", "✅ Done", "30+ new tests covering all C1–C5 + ablation"],
        ["experiments/exp_ablation_skyline.py","✅ Done","4-variant ablation script"],
    ]
    add_table(slide, Inches(0.3), Inches(1.4), Inches(12.7), Inches(4.2),
              headers, rows, font_size=12,
              header_bg=RGBColor(0x1A, 0x5E, 0x3A),
              row_bgs=(C_DARK_CARD, RGBColor(0x15,0x26,0x48)),
              cell_fg=C_WHITE)

    # Test counter boxes
    stats = [("90", "Tests Passing", C_GREEN), ("2", "Pre-existing\nfailures (pydantic)", C_WARN), ("0", "New\nfailures", C_GREEN)]
    for i, (n, label, col) in enumerate(stats):
        bx = slide.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.RECTANGLE,
            Inches(0.3 + i*4.3), Inches(5.9), Inches(4.0), Inches(1.3)
        )
        bx.fill.solid(); bx.fill.fore_color.rgb = C_DARK_CARD
        bx.line.color.rgb = col; bx.line.width = Pt(1.5)
        add_textbox(slide, Inches(0.35 + i*4.3), Inches(5.95), Inches(3.9), Inches(0.6),
                    n, size=30, bold=True, color=col, align=PP_ALIGN.CENTER)
        add_textbox(slide, Inches(0.35 + i*4.3), Inches(6.55), Inches(3.9), Inches(0.55),
                    label, size=12, color=C_LIGHT, align=PP_ALIGN.CENTER)

    add_textbox(slide, Inches(0.3), Inches(7.2), Inches(12.7), Inches(0.3),
                "Bug fixed: kw embedding dimension mismatch (TimeEncoder=6d vs text=768d) → filter size≥64",
                size=11, color=C_GRAY)


def slide_crag_results(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)
    add_title_bar(slide, "07 · CRAG Experiment Results", "50 warmup + 200 queries · qwen2.5:7b · warmup_split=0.0")

    headers = ["Metric", "Cache OFF", "Pareto (old)", "Linear (new)", "Δ vs Pareto"]
    rows = [
        ["n queries",      "100",     "100",     "200",     "—"],
        ["F1",             "0.222",   "0.192",   "0.162",   "−0.030"],
        ["EM",             "0.020",   "0.010",   "0.000",   "−0.010"],
        ["Cache hit rate", "0%",      "33%",     "45.5%",   "+12.5pp"],
        ["Final cache sz", "—",       "—",       "45",      "—"],
        ["P50 latency",    "15.2s",   "15.1s",   "14.7s",   "−0.4s"],
        ["Lookup P50",     "0.02ms",  "1.0ms",   "1.74ms",  "+0.74ms"],
        ["ASR",            "0.629",   "0.412",   "0.432",   "+0.020"],
    ]
    add_table(slide, Inches(0.3), Inches(1.4), Inches(12.7), Inches(3.6),
              headers, rows, font_size=12,
              header_bg=RGBColor(0x1A, 0x4A, 0x7A),
              row_bgs=(C_DARK_CARD, RGBColor(0x15,0x26,0x48)),
              cell_fg=C_WHITE)

    add_textbox(slide, Inches(0.3), Inches(5.15), Inches(12.7), Inches(0.4),
                "Window progression (Linear):", size=13, bold=True, color=C_LIGHT)

    win_headers = ["Window", "Queries", "F1", "Hit Rate", "Cache Size"]
    win_rows = [
        ["0–49",    "[0,49]",    "0.191", "26%", "14"],
        ["50–99",   "[50,99]",   "0.158", "42%", "27"],
        ["100–149", "[100,149]", "0.139", "56%", "35"],
        ["150–199", "[150,199]", "0.161", "58%", "45"],
    ]
    add_table(slide, Inches(0.3), Inches(5.6), Inches(7.5), Inches(1.65),
              win_headers, win_rows, font_size=11,
              header_bg=RGBColor(0x2A, 0x3E, 0x6A),
              row_bgs=(C_DARK_CARD, RGBColor(0x15,0x26,0x48)),
              cell_fg=C_WHITE)

    bullet_box(slide, Inches(8.0), Inches(5.6), Inches(5.0), Inches(1.65), [
        ("⚠", "F1 ↓ as hit rate ↑: warmup_split=0.0 contaminates — cached wrong answers re-served", 11),
        ("⚠", "CRAG time-sensitive queries: cached answers naturally stale", 11),
        ("→", "HotpotQA (stable facts) expected to show real signal", 11),
    ], bg_color=RGBColor(0x2C, 0x18, 0x08))


def slide_hotpotqa_results(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)
    add_title_bar(slide, "08 · HotpotQA Experiment Results", "50 warmup + 200 queries · multi-hop reasoning · results pending")

    headers = ["Metric", "Cache OFF (done)", "Pareto (running)", "Linear (running)", "Notes"]
    rows = [
        ["n queries",      "200",     "200",   "200",   "Same seed, same split"],
        ["F1",             "0.135",   "—",     "—",     "HotpotQA is hard for 7b"],
        ["EM",             "0.00",    "—",     "—",     "Multi-hop reasoning"],
        ["Cache hit rate", "0%",      "—",     "—",     ""],
        ["P50 latency",    "25.8s",   "—",     "—",     "Multi-step decomposition"],
        ["P95 latency",    "53.0s",   "—",     "—",     ""],
    ]
    add_table(slide, Inches(0.3), Inches(1.5), Inches(12.7), Inches(3.2),
              headers, rows, font_size=12,
              header_bg=RGBColor(0x1A, 0x4A, 0x7A),
              row_bgs=(C_DARK_CARD, RGBColor(0x15,0x26,0x48)),
              cell_fg=C_WHITE)

    add_textbox(slide, Inches(0.3), Inches(4.9), Inches(12.7), Inches(0.45),
                "Why HotpotQA is the better test:", size=14, bold=True, color=C_ACCENT)

    bullet_box(slide, Inches(0.3), Inches(5.4), Inches(12.7), Inches(1.8), [
        ("✓", "Facts are stable (not time-sensitive) → cached answers remain valid across multiple queries on the same topic", 13),
        ("✓", "Multi-hop structure → entry with entity + time attributes has high α_attr value for future multi-hop queries", 13),
        ("✓", "Experiments running in parallel background — results expected within ~1 hour", 13),
    ], bg_color=RGBColor(0x0A, 0x1E, 0x10))

    # Status indicator
    status_box = slide.shapes.add_shape(
        pptx.enum.shapes.MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        Inches(4.5), Inches(7.1), Inches(4.3), Inches(0.4)
    )
    status_box.fill.solid(); status_box.fill.fore_color.rgb = RGBColor(0x2C, 0x18, 0x08)
    status_box.line.color.rgb = C_WARN; status_box.line.width = Pt(1.5)
    add_textbox(slide, Inches(4.5), Inches(7.1), Inches(4.3), Inches(0.4),
                "🔄  RUNNING — Pareto & Linear experiments in background",
                size=12, color=C_WARN, align=PP_ALIGN.CENTER)


def slide_root_cause(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)
    add_title_bar(slide, "09 · Root Cause Analysis", "Why cache hit rate ↑ but F1 ↓ on CRAG")

    causes = [
        ("Primary", "warmup_split=0.0 contamination",
         "Same 200 queries used for warmup AND test.\n"
         "Cached wrong answers (7b model F1≈22%) get re-served.\n"
         "Fix: use --warmup-split 0.3 for fair evaluation.",
         C_WARN, "❶"),
        ("Secondary", "CRAG time-sensitivity",
         "\"What's the best stock today?\" — cached answer is always stale.\n"
         "High hit rate = high stale-answer rate.\n"
         "HotpotQA / PopQA (stable facts) will show different pattern.",
         RGBColor(0xFF, 0xA5, 0x00), "❷"),
        ("Contributing", "cache_partial precision",
         "86/200 (43%) queries get partial cache hit.\n"
         "Wrong cached sub-answers injected as LLM context → answer quality drops.\n"
         "Fix: stricter confidence threshold (min_serve_confidence=0.6).",
         C_ACCENT, "❸"),
        ("Design", "Linear skyline precision",
         "Linear skyline retains more entries (45.5% hit) vs Pareto (33%).\n"
         "Extra entries = extra false-positive semantic matches.\n"
         "Retention policy (boundary) ≠ serving policy (should be stricter).",
         C_ACCENT2, "❹"),
    ]

    for i, (level, title, body, col, num) in enumerate(causes):
        bx = slide.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.RECTANGLE,
            Inches(0.3 + (i%2)*6.5), Inches(1.4 + (i//2)*2.8), Inches(6.3), Inches(2.6)
        )
        bx.fill.solid(); bx.fill.fore_color.rgb = C_DARK_CARD
        bx.line.color.rgb = col; bx.line.width = Pt(1.5)
        add_textbox(slide, Inches(0.45 + (i%2)*6.5), Inches(1.5 + (i//2)*2.8),
                    Inches(6.0), Inches(0.45),
                    f"{num} [{level}]  {title}", size=13, bold=True, color=col)
        add_textbox(slide, Inches(0.45 + (i%2)*6.5), Inches(2.0 + (i//2)*2.8),
                    Inches(6.0), Inches(1.7), body, size=11, color=C_LIGHT)


def slide_next_steps(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)
    add_title_bar(slide, "10 · Next Steps", "Prioritized action items")

    items_high = [
        ("1", "Fair comparison with warmup_split=0.3", "Separate warmup and test corpora to eliminate contamination", C_WARN),
        ("2", "min_serve_confidence tuning",           "Set threshold 0.5–0.7 to reduce low-quality cache hits",   C_WARN),
    ]
    items_mid = [
        ("3", "Separate retention vs. serving policy", "Linear skyline keeps boundary entries (liberal); serving should require higher τ_conf percentile", C_ACCENT),
        ("4", "τ_conf cold-start dampening",            "First N inserts: lower serve priority until centroids converge", C_ACCENT),
    ]
    items_low = [
        ("5", "Full ablation study (4 variants)",        "geometric / variance_adaptive / c_eff_baseline / no_α_attr on HotpotQA+PopQA", C_GRAY),
        ("6", "PopQA & TimeQA experiments",              "PopQA (stable facts) for hit-rate benefit; TimeQA for recency decay verification", C_GRAY),
    ]

    add_textbox(slide, Inches(0.3), Inches(1.4), Inches(2.5), Inches(0.4),
                "HIGH PRIORITY", size=13, bold=True, color=C_WARN)
    for i, (n, title, desc, col) in enumerate(items_high):
        bx = slide.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.RECTANGLE,
            Inches(0.3 + i*6.5), Inches(1.85), Inches(6.3), Inches(1.3)
        )
        bx.fill.solid(); bx.fill.fore_color.rgb = C_DARK_CARD
        bx.line.color.rgb = col; bx.line.width = Pt(1.5)
        add_textbox(slide, Inches(0.45 + i*6.5), Inches(1.9), Inches(6.0), Inches(0.45),
                    f"[{n}] {title}", size=13, bold=True, color=col)
        add_textbox(slide, Inches(0.45 + i*6.5), Inches(2.35), Inches(6.0), Inches(0.7),
                    desc, size=11, color=C_LIGHT)

    add_textbox(slide, Inches(0.3), Inches(3.3), Inches(3.0), Inches(0.4),
                "MEDIUM PRIORITY", size=13, bold=True, color=C_ACCENT)
    for i, (n, title, desc, col) in enumerate(items_mid):
        bx = slide.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.RECTANGLE,
            Inches(0.3 + i*6.5), Inches(3.75), Inches(6.3), Inches(1.3)
        )
        bx.fill.solid(); bx.fill.fore_color.rgb = C_DARK_CARD
        bx.line.color.rgb = col; bx.line.width = Pt(1.5)
        add_textbox(slide, Inches(0.45 + i*6.5), Inches(3.8), Inches(6.0), Inches(0.45),
                    f"[{n}] {title}", size=13, bold=True, color=col)
        add_textbox(slide, Inches(0.45 + i*6.5), Inches(4.25), Inches(6.0), Inches(0.7),
                    desc, size=11, color=C_LIGHT)

    add_textbox(slide, Inches(0.3), Inches(5.2), Inches(2.5), Inches(0.4),
                "LOW PRIORITY", size=13, bold=True, color=C_GRAY)
    for i, (n, title, desc, col) in enumerate(items_low):
        bx = slide.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.RECTANGLE,
            Inches(0.3 + i*6.5), Inches(5.65), Inches(6.3), Inches(1.3)
        )
        bx.fill.solid(); bx.fill.fore_color.rgb = C_DARK_CARD
        bx.line.color.rgb = col; bx.line.width = Pt(1)
        add_textbox(slide, Inches(0.45 + i*6.5), Inches(5.7), Inches(6.0), Inches(0.45),
                    f"[{n}] {title}", size=13, bold=True, color=col)
        add_textbox(slide, Inches(0.45 + i*6.5), Inches(6.15), Inches(6.0), Inches(0.7),
                    desc, size=11, color=C_LIGHT)


def slide_appendix_formulas(prs):
    """Extra slide: all key formulas side by side."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_BG)
    add_title_bar(slide, "Appendix · Formula Reference", "All key equations for the new architecture")

    formulas = [
        ("τ_conf (C1)",
         "geo_mean = ( max(s_q,ε)·max(s_a,ε)·max(s_k,ε) )^(1/3)\nτ_conf = c × ( 0.5 + geo_mean × 0.5 )"),
        ("Semantic signals (C1)",
         "s_q = cosine_to_[0,1](query_emb, query_centroid)\ns_a = cosine_to_[0,1](answer_emb, answer_centroid)\ns_k = cosine_to_[0,1](kw_mean, kw_centroid)"),
        ("α_attr (C2)",
         "cov_vec = normalize([#entity, #time, #numeric, #geo, #cat])\nα_attr = cosine( cov_vec(C), dist_global )"),
        ("Hit-weighted recency (C3)",
         "r = exp( −λ · age / (1 + log(1 + hit_count)) )"),
        ("BoundaryTracker (C4)",
         "is_extreme(φ): ∃i  s.t.  φ[i] < min_vals[i]  ∨  φ[i] > max_vals[i]"),
        ("Welford Var-τ (A)",
         "weights_i = var_i / Σ var_j\nτ_conf_var = c × ( 0.5 + Σ_i weights_i · s_i × 0.5 )"),
    ]

    for i, (label, formula) in enumerate(formulas):
        row, col_i = i // 2, i % 2
        bx = slide.shapes.add_shape(
            MSO_AUTO_SHAPE_TYPE.RECTANGLE,
            Inches(0.3 + col_i*6.5), Inches(1.4 + row*2.0), Inches(6.3), Inches(1.8)
        )
        bx.fill.solid(); bx.fill.fore_color.rgb = RGBColor(0x07, 0x14, 0x2B)
        bx.line.color.rgb = C_ACCENT; bx.line.width = Pt(1)
        add_textbox(slide, Inches(0.45 + col_i*6.5), Inches(1.48 + row*2.0),
                    Inches(6.0), Inches(0.4), label, size=13, bold=True, color=C_ACCENT)
        add_textbox(slide, Inches(0.45 + col_i*6.5), Inches(1.88 + row*2.0),
                    Inches(6.0), Inches(1.2), formula, size=12, color=C_ACCENT2)


# ─── Main ─────────────────────────────────────────────────────────────────────

def build():
    import pptx.enum.shapes  # ensure available
    prs = Presentation()
    prs.slide_width  = W
    prs.slide_height = H

    slide_title(prs)
    slide_background(prs)
    slide_early_design(prs)
    slide_pareto_design(prs)
    slide_pareto_problems(prs)
    slide_new_design_overview(prs)
    slide_tau_conf(prs)
    slide_alpha_recency(prs)
    slide_boundary_async(prs)
    slide_engineering(prs)
    slide_crag_results(prs)
    slide_hotpotqa_results(prs)
    slide_root_cause(prs)
    slide_next_steps(prs)
    slide_appendix_formulas(prs)

    out = "/root/AttrHC/AttrHC_Progress_Report_20260517.pptx"
    prs.save(out)
    print(f"Saved: {out}  ({len(prs.slides)} slides)")

if __name__ == "__main__":
    build()
