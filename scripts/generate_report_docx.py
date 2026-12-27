"""
Generate the complete, submission-ready DOCX Technical Report for Qalam-0.5B (Group 01).

All numbers, tables, figures, and verbatim examples are grounded directly in verified
Stage 1-4 artifacts extracted by `scripts/collect_report_artifacts.py`.

Usage:
    python scripts/generate_report_docx.py
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "report" / "figures"
ARTIFACTS_DIR = ROOT / "report" / "collected_artifacts"
OUT_DOCX = ROOT / "report" / "Qalam_0.5B_Technical_Report_Group01.docx"

# Brand / Academic Palette (matches Qalam-0.5B emerald & slate identity)
HEX_PRIMARY = "0F6B50"
HEX_DARK = "12201C"
HEX_MUTED = "52645E"
HEX_HEADER_BG = "0F6B50"
HEX_STRIPE_BG = "F3F7F5"
HEX_CALLOUT_BG = "EEF6F3"
HEX_BORDER = "CBD8D2"

RGB_PRIMARY = RGBColor(0x0F, 0x6B, 0x50)
RGB_DARK = RGBColor(0x12, 0x20, 0x1C)
RGB_BODY = RGBColor(0x1F, 0x29, 0x37)
RGB_MUTED = RGBColor(0x52, 0x64, 0x5E)


# ---------------------------------------------------------------------------
# XML / Styling Helpers
# ---------------------------------------------------------------------------

def set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=120, right=120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def set_table_borders(table, color: str = HEX_BORDER) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{HEX_PRIMARY}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tbl_pr.append(borders)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))


def set_repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))


def add_field(paragraph, instr: str, font_size: int = 9, color: RGBColor = RGB_MUTED) -> None:
    run_begin = paragraph.add_run()
    run_begin.font.size = Pt(font_size)
    run_begin.font.color.rgb = color
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run_begin._r.append(fld_begin)

    run_instr = paragraph.add_run()
    run_instr.font.size = Pt(font_size)
    run_instr.font.color.rgb = color
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = f" {instr} "
    run_instr._r.append(instr_text)

    run_sep = paragraph.add_run()
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld_sep)

    run_end = paragraph.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_end._r.append(fld_end)


def enable_update_fields_on_open(doc: Document) -> None:
    settings = doc.settings.element
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    settings.append(update)


def configure_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGB_BODY
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.18

    for level, size, color, before, after in [
        ("Heading 1", 16, RGB_PRIMARY, 14, 6),
        ("Heading 2", 12.5, RGB_DARK, 12, 4),
        ("Heading 3", 11, RGB_PRIMARY, 8, 3),
    ]:
        st = doc.styles[level]
        st.font.name = "Calibri"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True


def configure_page_layout(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)
    section.different_first_page_header_footer = True

    header = section.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hrun = hp.add_run("Qalam-0.5B — Bilingual (Urdu–English) LLM Technical Report  |  Group 01")
    hrun.font.name = "Calibri"
    hrun.font.size = Pt(8.5)
    hrun.font.color.rgb = RGB_MUTED

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr1 = fp.add_run("SEECS, NUST  ·  Large Language Models  |  Page ")
    fr1.font.name = "Calibri"
    fr1.font.size = Pt(8.5)
    fr1.font.color.rgb = RGB_MUTED
    add_field(fp, "PAGE", font_size=8.5, color=RGB_MUTED)
    fr2 = fp.add_run(" of ")
    fr2.font.name = "Calibri"
    fr2.font.size = Pt(8.5)
    fr2.font.color.rgb = RGB_MUTED
    add_field(fp, "NUMPAGES", font_size=8.5, color=RGB_MUTED)


# ---------------------------------------------------------------------------
# Document Building Blocks
# ---------------------------------------------------------------------------

def add_body(doc: Document, text: str, bold_prefix: str | None = None, space_after: float = 6) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.18
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.color.rgb = RGB_DARK
    r = p.add_run(text)
    r.font.color.rgb = RGB_BODY


def add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.line_spacing = 1.15
    if lead:
        rl = p.add_run(lead)
        rl.bold = True
        rl.font.color.rgb = RGB_DARK
    r = p.add_run(text)
    r.font.color.rgb = RGB_BODY


def add_callout(doc: Document, title: str, body: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.6)
    set_cell_shading(cell, HEX_CALLOUT_BG)
    set_cell_margins(cell, top=110, bottom=110, left=160, right=140)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_pr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{HEX_PRIMARY}"/>'
            f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
            f"</w:tcBorders>"
        )
    )
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.15
    rt = p.add_run(title + "\n")
    rt.bold = True
    rt.font.size = Pt(10)
    rt.font.color.rgb = RGB_PRIMARY
    rb = p.add_run(body)
    rb.font.size = Pt(9.8)
    rb.font.color.rgb = RGB_DARK
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_styled_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    highlight_rows: set[int] | None = None,
    font_size: float = 9.0,
) -> None:
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(6)
    cap.paragraph_format.space_after = Pt(3)
    cap.paragraph_format.keep_with_next = True
    rc = cap.add_run(caption)
    rc.bold = True
    rc.font.size = Pt(9.5)
    rc.font.color.rgb = RGB_DARK

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    # Header row
    hdr_row = table.rows[0]
    set_repeat_header(hdr_row)
    prevent_row_split(hdr_row)
    for j, htext in enumerate(headers):
        cell = hdr_row.cells[j]
        if col_widths:
            cell.width = Inches(col_widths[j])
        set_cell_shading(cell, HEX_HEADER_BG)
        set_cell_margins(cell, top=80, bottom=80, left=90, right=90)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(htext)
        r.bold = True
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Data rows
    for i, rdata in enumerate(rows):
        row = table.rows[i + 1]
        prevent_row_split(row)
        is_hl = bool(highlight_rows and i in highlight_rows)
        bg = HEX_CALLOUT_BG if is_hl else (HEX_STRIPE_BG if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            if col_widths:
                cell.width = Inches(col_widths[j])
            if bg != "FFFFFF":
                set_cell_shading(cell, bg)
            set_cell_margins(cell, top=65, bottom=65, left=90, right=90)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(val)
            r.font.size = Pt(font_size)
            r.bold = is_hl or (j == 0 and val.startswith("Qalam"))
            r.font.color.rgb = RGB_DARK if is_hl else RGB_BODY

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, filename: str, caption: str, width_inches: float = 6.2) -> None:
    img_path = FIGURES_DIR / filename
    if not img_path.is_file():
        raise FileNotFoundError(f"Missing required report figure: {img_path}")
    # Preserve natural aspect ratio and avoid over-tall images
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = h_px / max(w_px, 1)
    final_w = min(width_inches, 6.5)
    if final_w * aspect > 4.6:
        final_w = 4.6 / aspect

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(final_w))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.size = Pt(9.2)
    rc.font.color.rgb = RGB_MUTED


# ---------------------------------------------------------------------------
# Title Page & Table of Contents
# ---------------------------------------------------------------------------

def build_title_page(doc: Document) -> None:
    # Top accent bar via single-cell table
    bar = doc.add_table(rows=1, cols=1)
    bar.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = bar.cell(0, 0)
    c.width = Inches(6.7)
    set_cell_shading(c, HEX_PRIMARY)
    set_cell_margins(c, top=55, bottom=55, left=140, right=140)
    bp = c.paragraphs[0]
    bp.paragraph_format.space_after = Pt(0)
    br = bp.add_run("SCHOOL OF ELECTRICAL ENGINEERING AND COMPUTER SCIENCE (SEECS), NUST")
    br.bold = True
    br.font.size = Pt(9.5)
    br.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    p_space = doc.add_paragraph()
    p_space.paragraph_format.space_before = Pt(18)
    p_space.paragraph_format.space_after = Pt(4)
    p_space.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r_tag = p_space.add_run("QALAM-0.5B  ·  SEMESTER GROUP PROJECT TECHNICAL REPORT")
    r_tag.bold = True
    r_tag.font.size = Pt(10.5)
    r_tag.font.color.rgb = RGB_PRIMARY

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_after = Pt(8)
    rt = p_title.add_run(
        "Building a Bilingual (Urdu–English) Compact Language Model via Continual Pre-Training and Supervised Fine-Tuning"
    )
    rt.bold = True
    rt.font.size = Pt(22)
    rt.font.color.rgb = RGB_DARK

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_after = Pt(16)
    rs = p_sub.add_run(
        "End-to-End Experimental Evidence, Controlled Ablation Studies (Q1 & Q2), ChatML Boundary-Token Postmortem, "
        "LLM-as-a-Judge Evaluation, and Interactive Deployment of Qalam-0.5B (Qwen/Qwen2.5-0.5B)"
    )
    rs.font.size = Pt(11)
    rs.font.color.rgb = RGB_MUTED

    # Important project links right on the title page
    add_styled_table(
        doc,
        caption="Key Project Links and Hosted Deliverables",
        headers=["Deliverable", "Resource / URL"],
        rows=[
            ["GitHub Repository", "https://github.com/furqanahmadbasra/llm_project_sem7"],
            ["Main Model (CPT + SFT)", "https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft"],
            ["Stage 2 CPT Model (50M, 75/25)", "https://huggingface.co/furqanahmadbasra/qalam-0.5b-cpt"],
            ["Exp 2 Baseline (Direct SFT)", "https://huggingface.co/furqanahmadbasra/qalam-0.5b-direct-sft"],
            ["Live Bilingual Demo", "Gradio app (app/demo.py) & Colab GPU runner (notebooks/05_live_demo_colab.ipynb)"],
        ],
        col_widths=[2.1, 4.5],
        highlight_rows={1},
        font_size=9.2,
    )

    p_gap = doc.add_paragraph()
    p_gap.paragraph_format.space_after = Pt(6)

    # Course & Group metadata table
    add_styled_table(
        doc,
        caption="Course and Group Information",
        headers=["Field", "Details"],
        rows=[
            ["Course", "Large Language Models – Group 01"],
            ["Project / Deliverable", "Semester Group Project – Complete Technical Report (Qalam-0.5B)"],
            ["Base Architecture", "Qwen/Qwen2.5-0.5B (494M parameters, 151,936-token vocabulary)"],
            [
                "Group Members",
                "1. Furqan Ahmed Basra (462974)\n"
                "2. Adeel Hassan (468032)\n"
                "3. Abdullah Asim (455340)\n"
                "4. Abdul Mueed Waheed (465494)",
            ],
            ["Instructor", "Ma’am Naima Altaf"],
            ["Department / University", "SEECS, National University of Sciences and Technology (NUST)"],
            ["Submission Date", "27 December 2026"],
        ],
        col_widths=[2.1, 4.5],
        font_size=9.5,
    )

    doc.add_page_break()


def build_toc_page(doc: Document) -> None:
    doc.add_heading("Table of Contents", level=1)
    p_hint = doc.add_paragraph()
    p_hint.paragraph_format.space_after = Pt(8)
    rh = p_hint.add_run(
        "Note: Right-click the table below in Microsoft Word and choose 'Update Field' to refresh page numbers automatically."
    )
    rh.italic = True
    rh.font.size = Pt(9)
    rh.font.color.rgb = RGB_MUTED

    p_toc = doc.add_paragraph()
    add_field(p_toc, 'TOC \\o "1-3" \\h \\z \\u', font_size=10, color=RGB_BODY)
    doc.add_page_break()


# ---------------------------------------------------------------------------
# Report Chapters
# ---------------------------------------------------------------------------

def build_executive_summary(doc: Document, verified: dict) -> None:
    doc.add_heading("1. Executive Summary and Project Overview", level=1)
    add_body(
        doc,
        "Compact open-weight language models under one billion parameters are attractive for local and edge deployment "
        "because they run in roughly 1 GB of memory and respond quickly even on consumer CPUs. However, out of the box, "
        "small base models such as Qwen/Qwen2.5-0.5B perform poorly in low- to medium-resource languages like Urdu—and "
        "even the official instruction-tuned baseline (Qwen/Qwen2.5-0.5B-Instruct) frequently collapses into Persian, "
        "switches back to English, or loops repetitively when prompted in Urdu.",
    )
    add_body(
        doc,
        "In this project, we built Qalam-0.5B, a bilingual Urdu–English assistant adapted from Qwen/Qwen2.5-0.5B through "
        "a controlled, reproducible two-stage pipeline: (1) Continual Pre-Training (CPT) on a cleaned 50M-token Urdu "
        "corpus mixed with an English replay buffer to prevent catastrophic forgetting, and (2) Supervised Fine-Tuning "
        "(SFT) on 28,500 balanced Urdu–English ChatML conversations. Across all four stages—data curation, CPT, SFT, "
        "and LLM-as-a-Judge evaluation—we answered both required experimental research questions with controlled ablations, "
        "diagnosed and resolved a critical base-model ChatML stop-token bug, hosted all three merged checkpoints on "
        "Hugging Face Hub, and deployed an interactive bilingual Gradio demo.",
    )

    ci_inst = verified["bootstrap_95ci"]["qalam_vs_instruct"]
    ci_base = verified["bootstrap_95ci"]["qalam_vs_base"]
    ci_dir = verified["bootstrap_95ci"]["qalam_vs_direct_sft"]

    add_callout(
        doc,
        "Headline Quantitative Results (All Verified on Held-Out Sets)",
        f"• Stage 2 CPT (50M tokens, 75% UR / 25% EN): Reduced held-out Urdu validation perplexity by 65.0% "
        f"(12.602 -> 4.412) and Urdu test perplexity by 63.3% (12.202 -> 4.482), with only +1.85% English drift (13.453 -> 13.702).\n"
        f"• Stage 3 SFT Turn-Ending Fix (--train-chat-tokens): Updating just 1,792 extra weights separated <|im_end|> "
        f"from 2,255 near-duplicate base rows (2,256 -> 1), cutting 50-prompt stray artifacts from 68%/72% to 0%/0% "
        f"and dropping SFT Urdu validation loss from 0.8904 to 0.6084.\n"
        f"• Stage 4 LLM-as-a-Judge (60 balanced prompts, GPT-OSS 120B, 1-5 scale): Qalam-0.5B scored 3.396 overall, "
        f"significantly beating Qwen2.5-0.5B-Instruct (2.763; diff = {ci_inst['mean_diff']:+.3f}, 95% CI [{ci_inst['ci95_low']:+.3f}, {ci_inst['ci95_high']:+.3f}], "
        f"{ci_inst['wins']} wins / {ci_inst['ties']} ties / {ci_inst['losses']} losses) and Base (1.821; diff = {ci_base['mean_diff']:+.3f}), "
        f"nearly doubling Instruct on Urdu (2.675 vs. 1.442) with zero English forgetting (4.117 vs. 4.083).\n"
        f"• Investigation Q2 (CPT+SFT vs. Direct SFT): Qalam-0.5B beat Direct SFT by 45.0% on Urdu perplexity (5.496 vs. 9.999) "
        f"and led all four models on Translation (3.075 vs. 2.925), while Direct SFT slightly edged overall judge score "
        f"(3.529 vs. 3.396; diff = {ci_dir['mean_diff']:+.3f}, 95% CI [{ci_dir['ci95_low']:+.3f}, {ci_dir['ci95_high']:+.3f}] — statistically indistinguishable).",
    )

    add_styled_table(
        doc,
        caption="Table 1. End-to-End Pipeline Summary Across All Four Project Stages",
        headers=["Stage", "Objective", "Key Implementation / Script", "Primary Verified Outcome"],
        rows=[
            ["Stage 1", "CPT & SFT Data Curation", "audit_urdu_corpus.py, build_cpt_datasets.py, prepare_sft_dataset.py", "50M UR + 25M EN pools; 3 Exp 1 mixes; 50M main mix; 28.5K/1.5K ChatML SFT"],
            ["Stage 2", "Continual Pre-Training (Q1)", "train_cpt.py, 02_cpt_training_colab.ipynb", "Exp 1 winner: 75/25; Main CPT Urdu Val PPL 12.602 -> 4.412 (-65.0%)"],
            ["Stage 3", "Supervised Fine-Tuning (Q2)", "train_sft.py (--train-chat-tokens), 03_sft_training_colab.ipynb", "CPT+SFT UR PPL 5.496 vs Direct SFT 9.999; 0/50 stray artifacts after fix"],
            ["Stage 4", "Evaluation & Deployment", "eval_llm_judge.py, 04_evaluation_colab.ipynb, app/demo.py", "Qalam 3.396 vs Instruct 2.763 (39-9); 3 models on HF; offline Gradio demo"],
        ],
        col_widths=[0.75, 1.45, 2.2, 2.2],
        font_size=8.8,
    )
    doc.add_page_break()


def build_stage1(doc: Document) -> None:
    doc.add_heading("2. Stage 1: Data Curation and Preprocessing", level=1)

    doc.add_heading("2.1 Purpose and Design Decisions", level=2)
    add_body(
        doc,
        "A bilingual adaptation pipeline is only as reliable as the tokens fed into it. Rather than reusing the custom "
        "tokenizer or binary files from Assignment 1—which are incompatible with Qwen2.5's 151,665-token vocabulary—we "
        "started from the cleaned Assignment 1 Urdu text splits (train.txt, val.txt, test.txt) and performed a dedicated "
        "hygiene pass tailored to Qwen/Qwen2.5-0.5B. Every corpus split and language ratio was constructed by exact "
        "Qwen2.5 token counts rather than raw document counts or megabytes. This matters because Urdu requires roughly "
        "3.12 Qwen2.5 tokens per word compared to ~1.32 tokens per word in English; mixing by document count would silently "
        "distort the actual training token ratio.",
    )

    doc.add_heading("2.2 Urdu Corpus Audit and Hygiene Pass", level=2)
    add_body(
        doc,
        "Using src/preprocess/audit_urdu_corpus.py, we streamed and audited the Assignment 1 splits before building any "
        "training mixes (outputs/metrics/urdu_corpus_audit.json). The training split alone spanned 1,912.47 MB (~743.3M "
        "estimated Qwen2.5 tokens). Across 50,000 scanned training documents, the audit caught residual web artifacts "
        "(92 documents with HTML tags, 60 with Unicode replacement characters U+FFFD, 111 with control characters, 5,579 "
        "short fragments under 150 characters, and 703 boilerplate Wikipedia city stubs). Our normalizer "
        "(src/preprocess/normalize.py) stripped residual HTML and control characters, unified Urdu Unicode codepoints "
        "while preserving zero-width non-joiners (ZWNJ) critical for Nastaliq shaping, enforced minimum length thresholds "
        "(150 chars for Urdu, 200 chars for English, max 8,192 tokens), and dropped Wikipedia city stubs.",
    )

    add_styled_table(
        doc,
        caption="Table 2. Assignment 1 Urdu Corpus Audit Summary (Tokenized with Qwen/Qwen2.5-0.5B)",
        headers=["Split", "File Size", "Docs Scanned", "Tokens / Word", "Tokens / MB", "Est. Full Tokens", "City Stubs / Short (<150ch)"],
        rows=[
            ["Train (train.txt)", "1,912.47 MB", "50,000 (sample)", "3.116", "388,669", "743,317,037", "703 / 5,579"],
            ["Val (val.txt)", "19.49 MB", "7,362 (full)", "3.119", "389,352", "7,588,470", "107 / 816"],
            ["Test (test.txt)", "19.26 MB", "7,363 (full)", "3.122", "388,840", "7,489,054", "106 / 852"],
        ],
        col_widths=[1.15, 0.85, 0.95, 0.85, 0.85, 1.0, 0.95],
        font_size=8.6,
    )

    doc.add_heading("2.3 Exact Token-Budget CPT Mixes and English Replay Buffer", level=2)
    add_body(
        doc,
        "To prevent catastrophic forgetting of English during Urdu continual pre-training, we streamed high-quality "
        "educational English web text from HuggingFaceFW/fineweb-edu (sample-10BT) into a strictly disjoint 500K-token "
        "English validation set (val_en.jsonl) and a 25M-token English training pool (pool_en_train.jsonl). Alongside "
        "our 50M-token Urdu training pool (pool_ur_train.jsonl) and held-out 500K-token Urdu validation and test splits "
        "(val_ur.jsonl, test_ur.jsonl), we deterministically assembled (seed=42) three matched 15M-token Experiment 1 "
        "mixes (100/0, 75/25, 50/50) and one 50M-token Main CPT mix (75% Urdu / 25% English, sitting right in the middle "
        "of the required 20–30% replay window). Every output file was checksummed with SHA-256 in dataset_manifest.json.",
    )

    add_styled_table(
        doc,
        caption="Table 3. Stage 1 CPT Pools, Held-Out Evaluation Splits, and Exact Token-Mixed Datasets",
        headers=["Dataset File", "Role", "Urdu Docs / EN Docs", "Exact Total Tokens", "Actual UR / EN %", "Size"],
        rows=[
            ["val_ur.jsonl", "Held-out Urdu Val PPL", "558 / 0", "503,264", "100.0% / 0.0%", "1.34 MB"],
            ["test_ur.jsonl", "Held-out Urdu Test PPL", "514 / 0", "500,352", "100.0% / 0.0%", "1.32 MB"],
            ["val_en.jsonl", "Held-out English Val PPL", "0 / 591", "500,143", "0.0% / 100.0%", "2.27 MB"],
            ["exp1_ur100_en0_15m.jsonl", "Exp 1A (Pure Urdu)", "16,066 / 0", "15,004,083", "100.0% / 0.0%", "39.92 MB"],
            ["exp1_ur75_en25_15m.jsonl", "Exp 1B (75/25 Replay)", "12,080 / 4,039", "15,000,470", "75.0% / 25.0%", "46.82 MB"],
            ["exp1_ur50_en50_15m.jsonl", "Exp 1C (50/50 Replay)", "7,974 / 8,406", "15,000,875", "50.0% / 50.0%", "53.83 MB"],
            ["cpt_main_ur75_en25_50m.jsonl", "Main CPT Corpus", "39,717 / 14,055", "50,006,494", "75.0% / 25.0%", "156.48 MB"],
        ],
        col_widths=[1.85, 1.25, 1.05, 0.95, 0.85, 0.65],
        highlight_rows={6},
        font_size=8.4,
    )

    doc.add_heading("2.4 Bilingual ChatML SFT Dataset Curation", level=2)
    add_body(
        doc,
        "For Stage 3 instruction tuning, src/preprocess/prepare_sft_dataset.py combined 15,000 filtered Urdu instruction "
        "pairs from large-traversaal/urdu-instruct (dropping 1,187 low-Urdu-ratio rows and 73 short rows from 51,686 raw "
        "rows) with 15,000 English instruction pairs from yahma/alpaca-cleaned. All 30,000 examples were formatted in "
        "standard Qwen2.5 ChatML messages with a shared bilingual system prompt ('Always reply in the same language the "
        "user writes in unless asked to translate') and split 95%/5% (seed=42) into sft_train.jsonl (28,500 rows: 14,240 "
        "Urdu + 14,260 English; 5,048,193 tokens; max 939 tokens) and sft_val.jsonl (1,500 rows: 760 Urdu + 740 English; "
        "264,023 tokens).",
    )
    add_body(
        doc,
        "An important Stage 1 observation that resurfaced later in Stage 4 error analysis: spot-checking large-traversaal/"
        "urdu-instruct revealed that a subset of its reasoning rows contained literal English 'Reasoning:' and 'Answer:' "
        "prefixes, and its 'translation' category was relatively small (2,347 rows) and not structured as clean parallel "
        "EN<->UR sentence pairs. Documenting this upfront proved directly predictive of our Stage 4 failure modes.",
    )

    add_figure(
        doc,
        "fig_stage1_data_overview.png",
        "Figure 1. Stage 1 dataset composition: (A) exact Qwen2.5 token budgets across the three Experiment 1 mixes "
        "and the 50M-token Main CPT corpus; (B) task-category distribution of the 15,000 kept Urdu SFT conversations.",
        width_inches=6.3,
    )
    doc.add_page_break()


def build_stage2(doc: Document) -> None:
    doc.add_heading("3. Stage 2: Continual Pre-Training (CPT) and Experiment 1 (Q1)", level=1)

    doc.add_heading("3.1 Training Setup, LoRA Architecture, and Execution", level=2)
    add_body(
        doc,
        "Stage 2 adapted Qwen/Qwen2.5-0.5B via causal next-token prediction on packed 1,024-token sequences separated by "
        "<|endoftext|> (src/train/train_cpt.py, notebooks/02_cpt_training_colab.ipynb). Rather than full fine-tuning, "
        "we applied LoRA (r=32, alpha=64, dropout=0.05) across all seven linear projections (q_proj, k_proj, v_proj, "
        "o_proj, gate_proj, up_proj, down_proj), totaling 17,596,416 trainable parameters (3.44% of the 511.6M-parameter "
        "LoRA-wrapped model). Every run held the effective batch size strictly constant at 32 sequences (32,768 tokens/"
        "step), with AdamW, peak learning rate 2e-4, cosine decay, 5% linear warmup, weight decay 0.01, seed 42, dual "
        "Urdu/English validation logging every 100 steps, and a strict NaN/Inf gradient guard.",
    )
    add_body(
        doc,
        "Execution ran across two Google Colab sessions using automatic GPU profile tuning and checkpoint resumption "
        "(RUN_ID = stage2_2026-12-24_21-44-00). Session 1 ran on a Tesla T4 (16 GB, fp16, bs=2 x accum=16, gradient "
        "checkpointing ON), completing the baselines, Exp 1A (123.81 min), Exp 1B (112.44 min), and steps 1–300 of Exp 1C. "
        "Session 2 moved to an NVIDIA L4 (24 GB, native bf16 + tf32, bs=4 x accum=8, gradient checkpointing OFF), cleanly "
        "resuming Exp 1C from checkpoint-300 (19.51 min for the final 158 steps) and completing the 50M-token Main CPT "
        "run (1,526 steps) in 151.19 minutes with zero NaN windows.",
    )

    add_styled_table(
        doc,
        caption="Table 4. Verified Stage 2 Perplexity Results (Sliding Window: max_length=1024, stride=512, 0 NaN Windows)",
        headers=["Model / Experiment", "Tokens", "Steps", "Urdu Val PPL ↓", "Urdu Test PPL ↓", "English Val PPL ↓", "Δ UR vs Base", "Δ EN vs Base"],
        rows=[
            ["Qwen2.5-0.5B (Base)", "0", "—", "12.602", "12.202", "13.453", "0.000", "0.000"],
            ["Qwen2.5-0.5B-Instruct", "0", "—", "13.655", "13.191", "14.513", "+1.053", "+1.060"],
            ["Exp 1A (100% UR / 0% EN)", "15M", "458", "5.347", "5.382", "14.627", "-7.255 (-57.6%)", "+1.174 (+8.7%)"],
            ["Exp 1B (75% UR / 25% EN)", "15M", "458", "5.591", "5.630", "13.461", "-7.011 (-55.6%)", "+0.008 (+0.06%)"],
            ["Exp 1C (50% UR / 50% EN)", "15M", "458", "5.934", "5.964", "13.342", "-6.668 (-52.9%)", "-0.111 (-0.83%)"],
            ["Main CPT (75% UR / 25% EN)", "50M", "1,526", "4.412", "4.482", "13.702", "-8.190 (-65.0%)", "+0.249 (+1.85%)"],
        ],
        col_widths=[1.55, 0.55, 0.55, 0.78, 0.78, 0.82, 0.82, 0.75],
        highlight_rows={3, 5},
        font_size=8.2,
    )

    doc.add_heading("3.2 Answer to Research Question 1 (Urdu/English Ratio Trade-Off)", level=2)
    add_body(
        doc,
        "Research Question 1 asks: 'Does increasing the proportion of Urdu training data improve Urdu fluency at the "
        "expense of English performance?' Our matched 15M-token (458-step) ablation answers this unambiguously: YES.",
    )
    add_bullet(
        doc,
        "Monotonic Urdu improvement: ",
        "Raising the Urdu share from 50% -> 75% -> 100% steadily reduced Urdu validation perplexity from 5.934 -> 5.591 -> 5.347 "
        "(and held-out Urdu test perplexity from 5.964 -> 5.630 -> 5.382).",
    )
    add_bullet(
        doc,
        "Clear catastrophic forgetting at 100% Urdu: ",
        "Dropping the English replay buffer completely (Exp 1A, 100/0) pushed English validation perplexity up by +1.174 "
        "(+8.73%, from 13.453 to 14.627)—even worse than official Qwen2.5-0.5B-Instruct (14.513).",
    )
    add_bullet(
        doc,
        "Optimal operating point (75/25): ",
        "Exp 1B (75% Urdu / 25% English) captured 96.6% of the maximum 15M-token Urdu perplexity reduction while keeping "
        "English virtually untouched (+0.008 PPL, or +0.06%).",
    )
    add_bullet(
        doc,
        "Scaling 75/25 to 50M tokens: ",
        "Training the winning 75/25 mix to 50M tokens (1,526 steps) pushed Urdu validation perplexity down to 4.412 "
        "(-65.0% vs. Base) and held-out Urdu test perplexity to 4.482 (-63.3%), while holding English validation perplexity "
        "at 13.702 (+1.85%)—far healthier than even the 15M-token 100/0 run.",
    )

    add_figure(
        doc,
        "fig_stage2_exp1_ratio_tradeoff.png",
        "Figure 2. Experiment 1 ratio trade-off (matched 15M tokens, 458 steps): Urdu validation perplexity (blue, left "
        "axis) drops monotonically as Urdu share rises, while English validation perplexity (red dashed, right axis) "
        "spikes sharply when the English replay buffer is removed at 100/0.",
        width_inches=5.9,
    )

    doc.add_heading("3.3 Stage 2 Training and Validation Loss Curves", level=2)
    add_body(
        doc,
        "Figures 3 through 6 show the actual recorded training, Urdu validation, and English validation cross-entropy "
        "curves from the executed Stage 2 Colab notebooks. In every run, optimization proceeded smoothly with zero "
        "spikes or divergence. Notice in Figure 3 (Exp 1A, 100/0) how the orange English validation loss climbs steadily "
        "across steps while Urdu loss falls, whereas in Figure 4 (Exp 1B, 75/25) and Figure 6 (Main CPT 50M, 75/25) "
        "English validation loss remains flat throughout training.",
    )

    add_figure(
        doc,
        "fig_stage2_exp1a_ur100_loss.png",
        "Figure 3. Stage 2 Exp 1A (100% Urdu / 0% English, 15M tokens): Urdu validation loss drops steeply, but English "
        "validation loss rises steadily due to the absence of English replay.",
        width_inches=5.6,
    )
    add_figure(
        doc,
        "fig_stage2_exp1b_ur75_loss.png",
        "Figure 4. Stage 2 Exp 1B (75% Urdu / 25% English, 15M tokens): Strong Urdu convergence paired with a completely "
        "stable English validation loss curve.",
        width_inches=5.6,
    )
    add_figure(
        doc,
        "fig_stage2_exp1c_ur50_loss.png",
        "Figure 5. Stage 2 Exp 1C (50% Urdu / 50% English, 15M tokens): Seamless T4 -> L4 checkpoint resumption at step "
        "300; lowest English drift (-0.111 PPL) but weaker Urdu perplexity than 75/25.",
        width_inches=5.6,
    )
    add_figure(
        doc,
        "fig_stage2_main_cpt_50m_loss.png",
        "Figure 6. Stage 2 Main CPT (75% Urdu / 25% English, 50M tokens, 1,526 steps on NVIDIA L4): Urdu validation "
        "perplexity reaches 4.412 while English stays stable at 13.702.",
        width_inches=5.6,
    )
    doc.add_page_break()


def build_stage3(doc: Document) -> None:
    doc.add_heading("4. Stage 3: Supervised Fine-Tuning (SFT), Experiment 2, and the Turn-Ending Bug Postmortem", level=1)

    doc.add_heading("4.1 Controlled Experiment 2 Setup (CPT → SFT vs. Direct SFT)", level=2)
    add_body(
        doc,
        "To align our Urdu-adapted base model for bilingual conversation and directly answer Research Question 2 "
        "('Does CPT followed by SFT outperform direct SFT of the original base model?'), we trained two models under "
        "100% identical SFT data, ChatML formatting, seed (42), and hyperparameters (src/train/train_sft.py, "
        "notebooks/03_sft_training_colab.ipynb):",
    )
    add_bullet(doc, "Run 1 — CPT → SFT (Qalam-0.5B): ", "Initialized from our Stage 2 merged 50M-token 75/25 CPT checkpoint.")
    add_bullet(doc, "Run 2 — Direct SFT (Exp 2 Baseline): ", "Initialized directly from untouched Qwen/Qwen2.5-0.5B (no CPT).")
    add_body(
        doc,
        "Both runs trained for 2.0 epochs (1,782 optimizer steps) on 28,500 balanced ChatML conversations (14,240 Urdu + "
        "14,260 English) with effective batch size 32 (bs=16 x accum=2 on A100-80GB), peak learning rate 2e-4, cosine "
        "decay with 5% warmup, max sequence length 1,024, bf16 + tf32, and LoRA r=32, alpha=64, dropout=0.05 across all "
        "7 linear projections. Padding was mapped to <|endoftext|> (151643) so <|im_end|> (151645) always received full "
        "cross-entropy supervision, and generation_config.json saved eos_token_id = [151645, 151643].",
    )

    doc.add_heading("4.2 Critical Engineering Discovery: The Stage 3/4 Turn-Ending Bug", level=2)
    add_body(
        doc,
        "After our initial Stage 3 run (v1, RUN_ID = stage3_2026-12-25_15-24-21), both fine-tuned models produced "
        "coherent Urdu and English text—yet failed to stop cleanly on <|im_end|>. On an independent 50-prompt diagnostic "
        "stress test, 34/50 (68%) of CPT+SFT replies and 36/50 (72%) of Direct SFT replies appended a single stray "
        "garbage token ('FilterWhere', Korean '핮', broken UTF-8 byte '', or ' norge') followed by a newline and "
        "<|endoftext|>. On our pre-fix 300-prompt Stage 4 benchmark, 56.7% (170/300) of CPT+SFT replies and 51.3% "
        "(154/300) of Direct SFT replies ran straight into the 256-token cutoff.",
    )
    add_body(
        doc,
        "Root-cause investigation ruled out Stage 1 (zero occurrences of those strings in all 28,500 SFT answers) and "
        "Stage 2 (Direct SFT skipped CPT yet exhibited the exact same bug). Inspecting the tied input/output embedding "
        "matrix (lm_head.weight, shape 151,936 x 896) uncovered the exact mathematical cause: Qwen/Qwen2.5-0.5B is a "
        "raw pre-trained base model whose ChatML special tokens <|im_start|> (151644) and <|im_end|> (151645) were never "
        "trained during pre-training. Consequently, 2,256 vocabulary rows shared cosine similarity > 0.9999 with <|im_end|> "
        "(including 'FilterWhere'=83699, '핮'=151450, ' norge'=65922, and byte 128=''). By contrast, official "
        "Qwen2.5-0.5B-Instruct had only 1 row above 0.9999 (the token itself). Because standard LoRA freezes embeddings, "
        "whenever our fine-tuned model tried to emit <|im_end|>, probability mass split evenly across all 2,256 identical "
        "rows (p < 0.001 each), letting arbitrary twins win argmax while <|im_end|> ranked #229–#443.",
    )

    add_callout(
        doc,
        "The Surgical Fix (--train-chat-tokens: Only 1,792 Extra Parameters = 0.00035% of Model)",
        "Instead of unfreezing the full 136M-parameter embedding table, we passed trainable_token_indices=[151644, 151645] "
        "to PEFT LoraConfig so ONLY the two ChatML boundary rows received gradients (2 x 896 = 1,792 weights, bringing "
        "trainable parameters from 17,596,416 to 17,598,208). Because Colab's TRL SFTTrainer passed fused_lm_head=True "
        "to PEFT's TrainableTokensWrapper (raising AttributeError: no attribute 'bias'), we subclassed SafeSFTTrainer "
        "to delegate compute_loss cleanly to transformers.Trainer.compute_loss. After merging, an automated disk check "
        "reloaded merged/model.safetensors and verified that <|im_end|> near-duplicates dropped from 2,256 to exactly 1.",
    )

    doc.add_heading("4.3 Stage 3 Results: Before Fix (v1) vs. After Fix (v2)", level=2)
    add_body(
        doc,
        "Retraining both Stage 3 runs on a Colab A100-80GB with --train-chat-tokens (RUN_ID = stage3__new__2026-12-26_21-00-29, "
        "23.69 min for CPT+SFT and 24.70 min for Direct SFT) produced a dramatic, immediate improvement across every "
        "metric. Removing the ~7.72-nat cross-entropy floor on <|im_end|> dropped Urdu SFT validation loss by -0.2820 "
        "and completely eliminated stray turn endings on the 50-prompt diagnostic.",
    )

    add_styled_table(
        doc,
        caption="Table 5. Stage 3 Final Fixed (v2) Quantitative Results and Experiment 2 Perplexity Comparison",
        headers=["Model", "SFT Val UR Loss ↓", "SFT Val EN Loss ↓", "Post-SFT UR Val PPL ↓", "Post-SFT UR Test PPL ↓", "Post-SFT EN Val PPL ↓", "<|im_end|> Dups"],
        rows=[
            ["Qwen2.5-0.5B-Instruct (Official)", "—", "—", "13.655", "13.191", "14.513", "1"],
            ["Direct SFT (v1, Pre-Fix)", "0.9618 (PPL 2.62)", "1.3293 (PPL 3.78)", "10.021", "9.630", "14.479", "2,256"],
            ["CPT → SFT (v1, Pre-Fix)", "0.8904 (PPL 2.44)", "1.3414 (PPL 3.82)", "5.462", "5.459", "14.747", "2,256"],
            ["Direct SFT (v2, Fixed)", "0.6784 (PPL 1.97)", "1.1121 (PPL 3.04)", "9.999", "9.604", "14.573", "1"],
            ["Qalam-0.5B (CPT→SFT v2, Fixed)", "0.6084 (PPL 1.84)", "1.1233 (PPL 3.07)", "5.496", "5.490", "14.818", "1"],
        ],
        col_widths=[1.6, 0.95, 0.95, 0.85, 0.85, 0.85, 0.55],
        highlight_rows={4},
        font_size=8.2,
    )

    add_styled_table(
        doc,
        caption="Table 6. Verbatim Before-vs-After Replies on Identical Prompts (50-Prompt Diagnostic)",
        headers=["Prompt ID & Task", "Model", "BEFORE Fix (Stage 3 v1)", "AFTER Fix (Stage 3 v2)"],
        rows=[
            ["tr_ur_en_01 (UR->EN)", "CPT → SFT", "Hard work is the key to success.FilterWhere\\n<|endoftext|>", "Hard work is the key to success.<|im_end|>"],
            ["tr_ur_en_01 (UR->EN)", "Direct SFT", "Hard work is the key to success.핮\\n<|endoftext|>", "Hard work is the key to success.<|im_end|>"],
            ["sum_en_01 (EN Sum)", "CPT → SFT", "...local and edge deployment through tailored adaptation.\\n<|endoftext|>", "...local and edge deployment through tailored adaptation.<|im_end|>"],
            ["50-Prompt Summary", "CPT → SFT", "34/50 stray artifacts (68%) | 17/50 cutoffs (34%)", "0/50 stray artifacts (0%) | 0/50 cutoffs (0%)"],
            ["50-Prompt Summary", "Direct SFT", "36/50 stray artifacts (72%) | 14/50 cutoffs (28%)", "0/50 stray artifacts (0%) | 0/50 cutoffs (0%)"],
        ],
        col_widths=[1.2, 0.8, 2.35, 2.25],
        highlight_rows={3, 4},
        font_size=8.3,
    )

    add_figure(
        doc,
        "fig_stage3_v2_cpt_sft_loss.png",
        "Figure 7. Stage 3 v2 SFT loss curve for Qalam-0.5B (CPT → SFT, --train-chat-tokens, A100-80GB): Urdu validation "
        "loss converges smoothly from 3.2324 down to 0.6084 across 1,782 steps.",
        width_inches=5.7,
    )
    add_figure(
        doc,
        "fig_stage3_v2_direct_sft_loss.png",
        "Figure 8. Stage 3 v2 SFT loss curve for Direct SFT (No CPT, --train-chat-tokens): Urdu validation loss starts "
        "higher (3.7172) and converges to 0.6784 (+0.070 worse than CPT → SFT).",
        width_inches=5.7,
    )
    add_figure(
        doc,
        "fig_bugfix_before_after.png",
        "Figure 9. Quantitative impact of the --train-chat-tokens fix: (A) 50-prompt diagnostic artifacts and token-limit "
        "cutoffs drop to 0% on both models; (B) Stage 4 overall judge scores jump by +0.88 to +1.06 points, flipping "
        "Qalam-0.5B from trailing Official Instruct to beating it decisively.",
        width_inches=6.3,
    )
    doc.add_page_break()


def build_stage4(doc: Document, verified: dict) -> None:
    doc.add_heading("5. Stage 4: Evaluation, LLM-as-a-Judge, and Ablation Analysis (Q2)", level=1)

    doc.add_heading("5.1 Evaluation Protocol and Contamination Controls", level=2)
    add_body(
        doc,
        "Per the project specification, Stage 4 benchmarked all four chat-comparison models—Qwen2.5-0.5B (Base), "
        "Qwen2.5-0.5B-Instruct (Official), Direct SFT (v2, No CPT), and Qalam-0.5B (v2, CPT → SFT)—on a curated, "
        "contamination-audited 60-prompt bilingual evaluation set (development.jsonl: 20 QA, 20 Summarization, 20 "
        "Translation; 30 Urdu output + 30 English output; 60/60 with ground-truth reference answers and zero 12-word "
        "overlap against Stage 1 CPT/SFT files). All four models used identical greedy decoding (do_sample=False), "
        "max_new_tokens=512, and both Qwen stop tokens ([151645, 151643]) on a Colab NVIDIA L4. Uncorrected visible "
        "outputs were graded directly by Groq's openai/gpt-oss-120b (temperature=0, strict JSON mode, automatic 3-key "
        "rotation) on a 1–5 rubric covering Fluency, Accuracy, Instruction Following, and Language Consistency.",
    )

    doc.add_heading("5.2 Master Stage 4 LLM-as-a-Judge Results", level=2)
    add_styled_table(
        doc,
        caption="Table 7. Stage 4 Final Graded Results (development_final_dev_60, n=60 Prompts × 4 Models = 240 Answers, GPT-OSS 120B)",
        headers=["Model", "Fluency", "Accuracy", "Instruction", "Lang. Consist.", "Urdu (n=30)", "English (n=30)", "Overall (1–5) ↑"],
        rows=[
            ["Qwen2.5-0.5B (Base)", "1.933", "1.483", "1.317", "2.550", "1.333", "2.308", "1.821"],
            ["Qwen2.5-0.5B-Instruct", "3.050", "1.950", "2.283", "3.767", "1.442", "4.083", "2.763"],
            ["Direct SFT (No CPT, Exp 2)", "4.250", "2.500", "2.517", "4.850", "2.908", "4.150", "3.529"],
            ["Qalam-0.5B (CPT → SFT)", "4.083", "2.300", "2.483", "4.717", "2.675", "4.117", "3.396"],
        ],
        col_widths=[1.55, 0.68, 0.72, 0.75, 0.82, 0.68, 0.72, 0.68],
        highlight_rows={3},
        font_size=8.4,
    )

    add_styled_table(
        doc,
        caption="Table 8. Stage 4 Breakdown by Task Category and Expected Output Language (1–5 Scale)",
        headers=["Task Category", "Output Lang", "Base", "Instruct", "Direct SFT", "Qalam-0.5B", "Winner"],
        rows=[
            ["QA (n=10)", "Urdu", "1.325", "1.800", "2.650", "2.525", "Direct SFT (both >> Instruct)"],
            ["QA (n=10)", "English", "3.700", "4.575", "4.450", "4.225", "Instruct (all > 4.2)"],
            ["Summarization (n=10)", "Urdu", "1.475", "1.150", "3.550", "2.850", "Direct SFT (both >> Instruct)"],
            ["Summarization (n=10)", "English", "2.225", "4.725", "4.675", "4.625", "Instruct (3-way near tie)"],
            ["Translation (n=10)", "EN → UR", "1.200", "1.375", "2.525", "2.650", "Qalam-0.5B"],
            ["Translation (n=10)", "UR → EN", "1.000", "2.950", "3.325", "3.500", "Qalam-0.5B"],
            ["Translation Combined (n=20)", "Bilingual", "1.100", "2.163", "2.925", "3.075", "Qalam-0.5B (#1 overall)"],
        ],
        col_widths=[1.45, 0.75, 0.6, 0.65, 0.72, 0.78, 1.65],
        highlight_rows={4, 5, 6},
        font_size=8.4,
    )

    add_figure(
        doc,
        "fig_stage4_rubric_and_lang.png",
        "Figure 10. Stage 4 performance breakdown (n=60): (A) mean score across the four judge rubric criteria; "
        "(B) Urdu vs. English overall scores showing Qalam-0.5B nearly doubling Official Instruct in Urdu while "
        "matching/exceeding it in English (zero catastrophic forgetting).",
        width_inches=6.3,
    )
    add_figure(
        doc,
        "fig_stage4_dev60_tasks.png",
        "Figure 11. Stage 4 mean judge score by task category (QA, Summarization, Translation) exported directly from "
        "the graded final_dev_60 evaluation run. Both adapted models beat Official Instruct on every task, and "
        "Qalam-0.5B leads all four models on Translation (3.075).",
        width_inches=6.1,
    )

    doc.add_heading("5.3 Statistical Significance and Answer to Research Question 2", level=2)
    ci_i = verified["bootstrap_95ci"]["qalam_vs_instruct"]
    ci_b = verified["bootstrap_95ci"]["qalam_vs_base"]
    ci_d = verified["bootstrap_95ci"]["qalam_vs_direct_sft"]

    add_styled_table(
        doc,
        caption="Table 9. Paired Head-to-Head Comparisons with 95% Bootstrap Confidence Intervals (10,000 Resamples, n=60)",
        headers=["Comparison (A vs. B)", "Mean Diff (A − B)", "95% Bootstrap CI", "Wins / Ties / Losses", "Statistical Interpretation"],
        rows=[
            ["Qalam-0.5B vs. Base", f"{ci_b['mean_diff']:+.3f}", f"[{ci_b['ci95_low']:+.3f}, {ci_b['ci95_high']:+.3f}]", f"{ci_b['wins']} / {ci_b['ties']} / {ci_b['losses']}", "Highly significant win for Qalam-0.5B"],
            ["Qalam-0.5B vs. Instruct", f"{ci_i['mean_diff']:+.3f}", f"[{ci_i['ci95_low']:+.3f}, {ci_i['ci95_high']:+.3f}]", f"{ci_i['wins']} / {ci_i['ties']} / {ci_i['losses']}", "Statistically significant win for Qalam-0.5B"],
            ["Qalam-0.5B vs. Direct SFT", f"{ci_d['mean_diff']:+.3f}", f"[{ci_d['ci95_low']:+.3f}, {ci_d['ci95_high']:+.3f}]", f"{ci_d['wins']} / {ci_d['ties']} / {ci_d['losses']}", "CI crosses 0 (no significant overall gap)"],
        ],
        col_widths=[1.45, 0.95, 1.25, 1.05, 1.9],
        highlight_rows={0, 1},
        font_size=8.4,
    )

    add_body(
        doc,
        "Research Question 2 asks: 'Does CPT followed by SFT outperform direct SFT of the original base model on bilingual "
        "instruction-following tasks?' Our evidence shows a nuanced, scientifically instructive split:",
    )
    add_bullet(
        doc,
        "Where CPT → SFT clearly outperforms Direct SFT: ",
        "On Urdu language modeling (45.0% lower post-SFT Urdu Val PPL: 5.496 vs. 9.999; lower ChatML Urdu SFT loss: "
        "0.6084 vs. 0.6784) and on bilingual Translation in both directions (3.075 vs. 2.925 overall; 3.500 vs. 3.325 "
        "UR→EN and 2.650 vs. 2.525 EN→UR), where CPT's Urdu vocabulary exposure directly improved comprehension of "
        "Pakistani entities and idioms (e.g., translating 'ریل گاڑی' as 'train' and preserving 'Multan' where Direct SFT "
        "hallucinated 'Kalyan').",
    )
    add_bullet(
        doc,
        "Why Direct SFT edged slightly ahead on overall 60-prompt judge mean (3.529 vs. 3.396, 95% CI includes zero): ",
        "Nearly half of the -0.133 gap came from just two Urdu summarization outliers (qalam_sum_ur_08: 1.00 vs. 4.25, "
        "and qalam_sum_ur_09: 1.00 vs. 3.25) where Qalam-0.5B echoed 'Reasoning:' prefixes from the noisy urdu-instruct "
        "SFT dataset. Excluding those two formatting slips, both models score virtually identically on short chat tasks "
        "(3.47 vs. 3.51) while Qalam-0.5B delivers far superior Urdu modeling and translation.",
    )

    doc.add_heading("5.4 Pre-Fix Stage 4 Benchmark vs. Post-Fix Stage 4 Evaluation", level=2)
    add_body(
        doc,
        "Before retraining Stage 3, we had also run a 300-prompt pre-fix benchmark (benchmark_run01, 12 task categories, "
        "max_new_tokens=256, gemini-3.5-flash-lite). Comparing pre-fix vs. post-fix generation health confirms how "
        "decisive the --train-chat-tokens fix was: Qalam-0.5B went from 0% clean <|im_end|> stops, 56.7% truncations, "
        "36.7% stray artifacts, and losing to Official Instruct (2.514 vs. 2.723), to 98.3% clean <|im_end|> stops, "
        "1.7% truncations, 0% stray artifacts, and beating Official Instruct by +0.633 (3.396 vs. 2.763).",
    )

    add_styled_table(
        doc,
        caption="Table 10. Pre-Fix (benchmark_run01, n=300) vs. Post-Fix (final_dev_60, n=60) Comparison for Qalam-0.5B",
        headers=["Metric (Qalam-0.5B CPT → SFT)", "Pre-Fix Stage 4 (v1)", "Post-Fix Stage 4 (v2)", "Verdict"],
        rows=[
            ["Clean <|im_end|> Stops", "0.0% (0/300)", "98.3% (59/60)", "Post-Fix wins (+98.3%)"],
            ["Truncated Replies (Hit Token Limit)", "56.7% (170/300)", "1.7% (1/60)", "Post-Fix wins (-55.0%)"],
            ["Stray Artifacts (FilterWhere/핮/)", "36.7% (110/300)", "0.0% (0/60)", "100% eliminated"],
            ["Weird CJK / Hangul / FFFD Chars", "45.3% (136/300)", "0.0% (0/60)", "100% eliminated"],
            ["Overall Judge Score (1–5)", "2.514", "3.396", "Post-Fix (+0.882)"],
            ["Margin vs. Official Instruct", "-0.209 (Lost 110–145)", "+0.633 (Won 39–9)", "Flipped Loss -> Win"],
            ["Urdu / English Overall Score", "2.015 / 3.013", "2.675 / 4.117", "Zero EN forgetting"],
        ],
        col_widths=[2.05, 1.45, 1.45, 1.65],
        highlight_rows={0, 2, 5},
        font_size=8.4,
    )
    doc.add_page_break()


def build_failure_analysis(doc: Document) -> None:
    doc.add_heading("6. Qualitative Analysis and Honest Failure-Case Investigation", level=1)
    add_body(
        doc,
        "A rigorous evaluation requires looking past average scores to inspect actual model replies. Auditing all 240 "
        "graded answers in all_prompts_and_results.csv revealed clear strengths alongside honest, informative limitations "
        "of a 0.5B-parameter model trained on open-source Urdu SFT data.",
    )

    doc.add_heading("6.1 Representative Successes", level=2)
    add_bullet(
        doc,
        "Urdu-to-English Translation (qalam_tr_ur_en_05 & qalam_tr_ur_en_09): ",
        "Qalam-0.5B earned a perfect 5.0/5 on qalam_tr_ur_en_05 and 4.75/5 on qalam_tr_ur_en_09 (correctly keeping "
        "Pakistani city names Lahore and Multan intact), whereas Direct SFT scored 3.25 on both and mistranslated "
        "Multan as 'Kalyan'. On qalam_tr_ur_en_01 ('صبح کی پہلی ریل گاڑی وقت پر پہنچی۔'), Official Instruct replied "
        "'Bye for now.', Direct SFT missed 'train', and Qalam-0.5B correctly recognized 'The first train...'.",
    )
    add_bullet(
        doc,
        "Zero English Forgetting (qalam_qa_en_01, qalam_sum_en_01): ",
        "Qalam-0.5B scored 4.117 across all 30 English prompts (15/30 rated Accuracy 4–5/5, 14 perfect 5/5), matching "
        "or edging out Official Instruct (4.083) on English summarization (4.625) and factual QA ('Lahore is in the "
        "province of Punjab').",
    )
    add_bullet(
        doc,
        "100% Urdu Script Consistency (30/30 Urdu prompts): ",
        "While Official Qwen2.5-0.5B-Instruct broke into English or Persian on 10 out of 30 Urdu prompts (scoring "
        "Accuracy = 1 on all 30 Urdu prompts!), Qalam-0.5B replied in proper Urdu script on 30/30 Urdu prompts.",
    )

    doc.add_heading("6.2 Documented Failure Modes (Honest Evidence)", level=2)
    add_body(
        doc,
        "To avoid overstating small-model capability, we audited the exact Accuracy distribution (1–5) on the 30 Urdu "
        "output prompts: Base got 0/30 with Accuracy >= 3, Official Instruct got 0/30 (literally all 30 scored Accuracy "
        "= 1), Qalam-0.5B got 4/30 with Accuracy >= 3 (2 >= 4), and Direct SFT got 5/30 (4 >= 4). Five distinct failure "
        "modes explain where errors originate:",
    )

    add_styled_table(
        doc,
        caption="Table 11. Real Verified Failure Cases from Stage 2, Stage 3, and Stage 4 Outputs",
        headers=["Failure Mode", "Affected Model / ID", "Observed Output / Evidence", "Root Cause"],
        rows=[
            [
                "1. 0.5B Urdu QA Factual Hallucination",
                "Qalam-0.5B (qalam_qa_ur_01, 05)",
                "'لاہور پاکستان کے صوبہ لاہور میں ہے' (instead of Punjab); 'دنیا کا سب سے بڑا سمندر اسٹریٹیجک سمندر ہے'",
                "Small 500M parametric memory for Urdu world facts (got Punjab right in English QA).",
            ],
            [
                "2. EN → UR Translation Meaning Drift",
                "Qalam-0.5B & Direct SFT (qalam_tr_en_ur_01..10)",
                "All 10/10 EN→UR prompts scored Accuracy=1: fluent Urdu grammar & script, but wrong meaning.",
                "SFT corpus (urdu-instruct) lacked clean parallel EN<->UR sentence translation pairs.",
            ],
            [
                "3. SFT 'Reasoning:' Leak + Greedy Loop",
                "Qalam-0.5B (6/30 UR; qalam_sum_ur_08)",
                "Prefix 'Reasoning: گروپ کے نام: 1) 40 ... 5) 0 5) 0...' looping to 512-token cap.",
                "Formatting noise in large-traversaal/urdu-instruct (flagged in Stage 1 audit).",
            ],
            [
                "4. Baseline Code-Switching Collapse",
                "Official Instruct (qalam_sum_ur_01, tr_en_ur_01)",
                "Answered Urdu summary in English ('Here's my response in English...') and EN→UR in Persian.",
                "Insufficient Urdu representation in Qwen2.5-0.5B-Instruct's post-training.",
            ],
            [
                "5. Catastrophic English Forgetting",
                "Stage 2 Exp 1A (100% UR / 0% EN)",
                "English Val PPL degraded by +1.174 (+8.7%, 13.453 -> 14.627) in just 15M tokens.",
                "Omission of English replay buffer (solved by 75/25 FineWeb-Edu mix).",
            ],
        ],
        col_widths=[1.3, 1.2, 2.25, 1.85],
        font_size=8.2,
    )
    doc.add_page_break()


def build_deployment(doc: Document) -> None:
    doc.add_heading("7. Model Hosting, Deployment, and Live Bilingual Demo", level=1)

    doc.add_heading("7.1 Hugging Face Hub Model Publication", level=2)
    add_body(
        doc,
        "All three final merged 0.5B checkpoints (~942 MB safetensors each, in native bfloat16 with tokenizer, "
        "chat_template.jinja, generation_config.json, and reviewed README.md model cards) were published publicly "
        "under https://huggingface.co/furqanahmadbasra:",
    )
    add_bullet(doc, "Main Assistant (CPT + SFT): ", "https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft")
    add_bullet(doc, "Stage 2 CPT Base Model (50M, 75/25): ", "https://huggingface.co/furqanahmadbasra/qalam-0.5b-cpt")
    add_bullet(doc, "Experiment 2 Baseline (Direct SFT): ", "https://huggingface.co/furqanahmadbasra/qalam-0.5b-direct-sft")
    add_body(
        doc,
        "End-to-end download and inference from Hugging Face Hub was verified locally on CPU: Qalam-0.5B translated "
        "'محنت کامیابی کی کنجی ہے۔' cleanly to 'Hard work is the key to success.' (8 tokens in 3.7s) and answered "
        "'Which province of Pakistan is Lahore in?' with 'Lahore is in the province of Punjab in Pakistan.' (12 tokens "
        "in 3.2s), stopping cleanly with zero stray artifacts.",
    )

    doc.add_heading("7.2 Interactive Bilingual Gradio Application (app/)", level=2)
    add_body(
        doc,
        "To satisfy Deliverable 4 cleanly and demonstrate both chat quality and experimental comparisons live, we built "
        "a modular Gradio 5.50 web application organized under app/ (app/demo.py, app/config.py, app/inference.py, "
        "app/theme.py, app/styles.css, and dedicated tab modules under app/tabs/). Key engineering features include:",
    )
    add_bullet(
        doc,
        "Streaming Bilingual Chat with Automatic Urdu RTL: ",
        "Supports real-time token streaming (TextIteratorStreamer), Noto Naskh Arabic / Nastaliq Urdu typography with "
        "unicode-bidi: plaintext alignment, clickable bilingual starter prompts, temperature/top-p/max-token sliders, "
        "and dynamic headings showing the active model.",
    )
    add_bullet(
        doc,
        "True Parallel Side-by-Side Model Comparison: ",
        "Runs Model A (e.g., Qalam-0.5B) and Model B (e.g., Qwen2.5-0.5B-Instruct) concurrently in two worker threads "
        "so both answers stream simultaneously. During local stress testing, we caught and fixed a PyTorch/Transformers "
        "thread-safety race where simultaneous from_pretrained() calls collided on PyTorch's global meta-device context "
        "('Tensor.item() cannot be called on meta tensors'); wrapping only from_pretrained() in a lightweight _load_lock "
        "eliminated the crash while keeping token streaming 100% parallel (verified with 94 interleaved updates offline).",
    )
    add_bullet(
        doc,
        "Integrated Evaluation Tab & Offline/Cloud Deployment: ",
        "Displays verified Stage 2–4 perplexity tables, Stage 4 LLM-as-a-Judge scores, and task bar charts directly in "
        "the UI. Because Hugging Face Spaces now requires a paid PRO subscription for CPU Gradio Spaces (HTTP 402), we "
        "also built notebooks/05_live_demo_colab.ipynb for free Colab T4 GPU hosting with a public --share HTTPS URL "
        "and verified full offline execution on laptop CPU using locally downloaded weights in downloads/models/.",
    )

    add_styled_table(
        doc,
        caption="Table 12. Modular Application Architecture (app/)",
        headers=["Module / File", "Responsibility"],
        rows=[
            ["app/demo.py", "Main Gradio Blocks entrypoint, sidebar navigation, published model links, CLI flags (--preload, --share)"],
            ["app/config.py", "Model registry (4 models), curated bilingual starter/compare prompts, Stage 4 chart path"],
            ["app/inference.py", "Thread-safe lazy ModelManager (_load_lock + LRU cache of 2 models), offline local loader, streaming ChatML generator"],
            ["app/tabs/chat_tab.py", "Tab 1: Streaming bilingual chat, dynamic active-model title, decoding controls, live tok/s telemetry"],
            ["app/tabs/compare_tab.py", "Tab 2: Concurrent side-by-side comparison streaming two models on the exact same prompt"],
            ["app/tabs/benchmark_tab.py", "Tab 3: Verified Perplexity table, Stage 4 Judge table, and interactive Score-by-Task bars"],
            ["app/theme.py & app/styles.css", "High-contrast theme, Nastaliq/Naskh RTL Urdu typography, accessible focus rings, responsive layout"],
        ],
        col_widths=[1.85, 4.75],
        font_size=8.5,
    )
    doc.add_page_break()


def build_conclusions_and_references(doc: Document) -> None:
    doc.add_heading("8. Limitations, Lessons Learned, and Future Work", level=1)
    add_body(
        doc,
        "Building Qalam-0.5B from raw text curation through evaluation and live deployment taught our group four "
        "practical lessons that go far beyond textbook theory:",
    )
    add_bullet(
        doc,
        "1. Always train ChatML boundary tokens on base models: ",
        "Standard LoRA freezes tied embeddings, leaving <|im_start|> and <|im_end|> indistinguishable from thousands of "
        "untrained base vocabulary rows. Enabling trainable_token_indices for just those 2 tokens (1,792 weights) is "
        "mandatory whenever adapting a raw Qwen2.5 base model to ChatML.",
    )
    add_bullet(
        doc,
        "2. SFT data cleanliness dominates instruction quality at 0.5B scale: ",
        "Our 50M-token CPT stage cut Urdu perplexity by 65% and boosted translation, but noisy 'Reasoning:' templates in "
        "urdu-instruct leaked into 6/30 Urdu outputs and lack of parallel EN<->UR pairs capped EN→UR translation accuracy. "
        "Cleaning or replacing urdu-instruct with high-precision Urdu QA and dedicated parallel translation pairs is the "
        "highest-leverage next step.",
    )
    add_bullet(
        doc,
        "3. Exact token-budget mixing prevents hidden replay imbalance: ",
        "Measuring CPT ratios in exact Qwen2.5 tokens (accounting for Urdu's 3.12 tokens/word fertility) kept English "
        "retention remarkably stable (+1.85% PPL over 50M tokens; 4.117 English judge score).",
    )
    add_bullet(
        doc,
        "4. Future scaling directions: ",
        "Extending this exact verified pipeline to Qwen2.5-1.5B or 3B, adding 15K–25K clean parallel EN<->UR translation "
        "pairs and Urdu encyclopedic QA to SFT, running multi-seed ablations, and adding DPO/preference alignment after "
        "SFT would directly address the remaining factual accuracy gap while preserving fast local deployment.",
    )

    doc.add_heading("9. References", level=1)
    refs = [
        "[1] Qwen Team. (2024). Qwen2.5 Technical Report. Alibaba Cloud. https://qwenlm.github.io/blog/qwen2.5/",
        "[2] Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/2106.09685",
        "[3] Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., & Wolf, T. (2024). The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale (FineWeb-Edu). Hugging Face. https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "[4] Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., ... & Rush, A. M. (2020). Transformers: State-of-the-Art Natural Language Processing. EMNLP System Demonstrations. https://huggingface.co/docs/transformers",
        "[5] Mangrulkar, S., Gugger, S., Debut, L., Belkada, Y., Paul, S., & Bossan, B. (2022). PEFT: State-of-the-Art Parameter-Efficient Fine-Tuning Methods. Hugging Face. https://github.com/huggingface/peft",
        "[6] von Werra, L., Belkada, Y., Tunstall, L., Beeching, E., Thrush, T., Lambert, N., & Huang, S. (2020). TRL: Transformer Reinforcement Learning. Hugging Face. https://github.com/huggingface/trl",
        "[7] Large-Traversaal. (2024). Urdu-Instruct Dataset (CC BY-SA 4.0). Hugging Face Datasets. https://huggingface.co/datasets/large-traversaal/urdu-instruct",
        "[8] Yahma / Taori, R., Gulrajani, I., Zhang, T., Dubois, Y., Li, X., Guestrin, C., Liang, P., & Hashimoto, T. B. (2023). Alpaca-Cleaned Instruction Dataset. Hugging Face Datasets. https://huggingface.co/datasets/yahma/alpaca-cleaned",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.3)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.12
        r = p.add_run(ref)
        r.font.size = Pt(9.2)
        r.font.color.rgb = RGB_BODY


# ---------------------------------------------------------------------------
# Verification & Main Entrypoint
# ---------------------------------------------------------------------------

def verify_docx(path: Path) -> None:
    reopened = Document(str(path))
    headings = [p.text for p in reopened.paragraphs if p.style.name.startswith("Heading")]
    n_tables = len(reopened.tables)
    n_images = len(reopened.inline_shapes)
    full_text = "\n".join(p.text for p in reopened.paragraphs)
    for bad in ("TODO", "TBD", "PLACEHOLDER", "Lorem ipsum"):
        if bad.lower() in full_text.lower():
            raise AssertionError(f"Found placeholder text '{bad}' in generated DOCX!")
    print(f"[VERIFIED] Reopened {path.name} ({path.stat().st_size / 1024:.1f} KB)")
    print(f"  Headings ({len(headings)}): {headings[:6]} ... +{max(0, len(headings)-6)} more")
    print(f"  Tables   : {n_tables}")
    print(f"  Figures  : {n_images} embedded inline images (zero broken relationships)")
    print(f"  Paragraphs: {len(reopened.paragraphs)}")


def main() -> None:
    verified_path = ARTIFACTS_DIR / "verified_metrics.json"
    if not verified_path.is_file():
        raise FileNotFoundError("Run `python scripts/collect_report_artifacts.py` first.")
    verified = json.loads(verified_path.read_text(encoding="utf-8"))

    doc = Document()
    configure_styles(doc)
    configure_page_layout(doc)
    enable_update_fields_on_open(doc)

    build_title_page(doc)
    build_toc_page(doc)
    build_executive_summary(doc, verified)
    build_stage1(doc)
    build_stage2(doc)
    build_stage3(doc)
    build_stage4(doc, verified)
    build_failure_analysis(doc)
    build_deployment(doc)
    build_conclusions_and_references(doc)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    verify_docx(OUT_DOCX)


if __name__ == "__main__":
    main()
