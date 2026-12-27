r"""Generate a polished, publication-grade university technical report (PDF + full .tex)
for Qalam-0.5B (Group 01, SEECS, NUST).

Typography specification:
- Font family: Times New Roman throughout
- Main headings (H1 / \section): 14 pt bold
- Subheadings (H2 / \subsection): 12 pt bold
- Body text, figure/table captions, and references: 11 pt
- Crisp black/grey page border on every page + "Page X of Y" on pages 2+
- Colored figures with clean academic styling

Outputs:
- report/Qalam_0.5B_Technical_Report_Group01.pdf
- report/Qalam_0.5B_Technical_Report_Group01.tex
- report/figures_color/*.png
"""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
FIG_SRC = REPORT_DIR / "figures"
FIG_COLOR = REPORT_DIR / "figures_color"
COLLECTED_DIR = REPORT_DIR / "collected_artifacts"

PDF_OUT = REPORT_DIR / "Qalam_0.5B_Technical_Report_Group01.pdf"
TEX_OUT = REPORT_DIR / "Qalam_0.5B_Technical_Report_Group01.tex"
HTML_OUT = COLLECTED_DIR / "Qalam_0.5B_Technical_Report_Group01.html"

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

# Clean, readable academic chart palette
C_BLUE = "#1F5A96"
C_ORANGE = "#D96B27"
C_TEAL = "#2A8C82"
C_RED = "#B83B3B"
C_SLATE = "#6C7A89"
C_LIGHT = "#A6B5C5"


def setup_chart_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
        "font.size": 9.4,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#111111",
        "grid.color": "#DCDCDC",
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 240,
        "savefig.bbox": "tight",
    })


def compose_color_side_by_side(left_path: Path, right_path: Path, out_path: Path, gap: int = 24) -> None:
    im1 = Image.open(left_path).convert("RGB")
    im2 = Image.open(right_path).convert("RGB")
    target_h = max(im1.height, im2.height)
    if im1.height != target_h:
        im1 = im1.resize((int(im1.width * target_h / im1.height), target_h), Image.Resampling.LANCZOS)
    if im2.height != target_h:
        im2 = im2.resize((int(im2.width * target_h / im2.height), target_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (im1.width + im2.width + gap, target_h), (255, 255, 255))
    canvas.paste(im1, (0, 0))
    canvas.paste(im2, (im1.width + gap, 0))
    canvas.save(out_path, format="PNG")


def build_colored_figures() -> dict[str, Path]:
    FIG_COLOR.mkdir(parents=True, exist_ok=True)
    setup_chart_style()
    paths: dict[str, Path] = {}

    # Figure 1: Stage 1 dataset overview
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.05))
    mixes = ["Exp 1A\n(100/0)", "Exp 1B\n(75/25)", "Exp 1C\n(50/50)", "Main CPT\n(75/25)"]
    ur_m = np.array([15.00, 11.25, 7.50, 37.50])
    en_m = np.array([0.00, 3.75, 7.50, 12.50])
    x = np.arange(len(mixes))
    ax1.bar(x, ur_m, 0.52, label="Urdu Tokens (M)", color=C_BLUE)
    ax1.bar(x, en_m, 0.52, bottom=ur_m, label="English Replay (M)", color=C_ORANGE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mixes, fontsize=8.4)
    ax1.set_ylabel("Millions of Qwen2.5 Tokens")
    ax1.set_title("Stage 1: Exact CPT Token Mixes")
    ax1.set_ylim(0, 58)
    ax1.grid(axis="y", alpha=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, edgecolor="#CCCCCC", fontsize=8.0, loc="upper left")
    for i, tot in enumerate(ur_m + en_m):
        ax1.text(i, tot + 1.0, f"{tot:.0f}M", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    sft_cats = ["General QA", "Reasoning", "Creative", "Summary", "Translation", "Other"]
    sft_vals = [4920, 2980, 2410, 1890, 2347, 453]
    y = np.arange(len(sft_cats))
    bars = ax2.barh(y, sft_vals, color=C_TEAL, height=0.58)
    ax2.set_yticks(y)
    ax2.set_yticklabels(sft_cats, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlabel("Number of Urdu Conversations (out of 15,000)")
    ax2.set_title("Urdu SFT Task Breakdown")
    ax2.set_xlim(0, 5900)
    ax2.grid(axis="x", alpha=0.6)
    ax2.set_axisbelow(True)
    for bar in bars:
        w = bar.get_width()
        ax2.text(w + 80, bar.get_y() + bar.get_height() / 2, f"{int(w):,}", va="center", fontsize=8.0)

    fig.tight_layout(w_pad=2.2)
    p1 = FIG_COLOR / "fig1_stage1_data.png"
    fig.savefig(p1)
    plt.close(fig)
    paths["stage1"] = p1

    # Figure 2: Actual colored Colab CPT loss curves
    p2 = FIG_COLOR / "fig2_cpt_loss_panels.png"
    compose_color_side_by_side(
        FIG_SRC / "fig_stage2_exp1a_ur100_loss.png",
        FIG_SRC / "fig_stage2_main_cpt_50m_loss.png",
        p2,
    )
    paths["cpt_loss"] = p2

    # Figure 3: Held-out PPL & % Change from Base
    models = ["Base", "Exp 1C\n(50/50)", "Exp 1B\n(75/25)", "Exp 1A\n(100/0)", "Main CPT\n(75/25, 50M)"]
    ur_ppl = [12.602, 5.934, 5.591, 5.347, 4.412]
    en_ppl = [13.453, 13.342, 13.461, 14.627, 13.702]
    ur_pct = [(v - ur_ppl[0]) / ur_ppl[0] * 100 for v in ur_ppl]
    en_pct = [(v - en_ppl[0]) / en_ppl[0] * 100 for v in en_ppl]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.15))
    x = np.arange(len(models))
    w = 0.36
    b1 = ax1.bar(x - w / 2, ur_ppl, w, label="Urdu Val PPL", color=C_BLUE)
    b2 = ax1.bar(x + w / 2, en_ppl, w, label="English Val PPL", color=C_ORANGE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=8.2)
    ax1.set_ylabel("Perplexity (lower is better)")
    ax1.set_title("Held-Out Validation Perplexity")
    ax1.set_ylim(0, 17.5)
    ax1.grid(axis="y", alpha=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, edgecolor="#CCCCCC", fontsize=8.0, loc="upper right")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)

    b3 = ax2.bar(x - w / 2, ur_pct, w, label="Urdu change (%)", color=C_BLUE)
    b4 = ax2.bar(x + w / 2, en_pct, w, label="English change (%)", color=C_ORANGE)
    ax2.axhline(0, color="#222222", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=8.2)
    ax2.set_ylabel("Change vs. Base (%)")
    ax2.set_title("Relative Perplexity Change from Base")
    ax2.set_ylim(-74, 18)
    ax2.grid(axis="y", alpha=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=True, edgecolor="#CCCCCC", fontsize=8.0, loc="lower left")
    for bar in b3:
        h = bar.get_height()
        if abs(h) > 0.1:
            ax2.text(bar.get_x() + bar.get_width() / 2, h - 1.5, f"{h:.1f}%", ha="center", va="top", fontsize=7.1)
    for bar in b4:
        h = bar.get_height()
        if abs(h) > 0.05:
            va = "bottom" if h >= 0 else "top"
            off = 0.9 if h >= 0 else -1.2
            ax2.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.1f}%", ha="center", va=va, fontsize=7.1)

    fig.tight_layout(w_pad=2.2)
    p3 = FIG_COLOR / "fig3_cpt_ppl_tradeoff.png"
    fig.savefig(p3)
    plt.close(fig)
    paths["cpt_ppl"] = p3

    # Figure 4: Actual colored Colab Stage 3 v2 SFT loss curves
    p4 = FIG_COLOR / "fig4_sft_loss_panels.png"
    compose_color_side_by_side(
        FIG_SRC / "fig_stage3_v2_cpt_sft_loss.png",
        FIG_SRC / "fig_stage3_v2_direct_sft_loss.png",
        p4,
    )
    paths["sft_loss"] = p4

    # Figure 5: Before vs After --train-chat-tokens fix
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 2.95))
    cats = ["Stray Artifacts\n(50-prompt test)", "Token Cutoffs\n(50-prompt test)", "Stage 4 Cutoffs\n(Qalam-0.5B)"]
    v1_vals = [68.0, 34.0, 56.7]
    v2_vals = [0.0, 0.0, 1.7]
    x = np.arange(len(cats))
    w = 0.34
    a1 = ax1.bar(x - w / 2, v1_vals, w, label="Before Fix (v1)", color=C_RED)
    a2 = ax1.bar(x + w / 2, v2_vals, w, label="After Fix (v2)", color=C_TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.2)
    ax1.set_ylabel("Rate (% of replies, lower is better)")
    ax1.set_title("Turn-Ending Failure Rates Before vs. After Fix")
    ax1.set_ylim(0, 82)
    ax1.grid(axis="y", alpha=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, edgecolor="#CCCCCC", fontsize=8.0)
    for bar in list(a1) + list(a2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    m_labels = ["Base", "Instruct", "Direct SFT", "Qalam-0.5B"]
    pre_scores = [1.965, 2.723, 2.473, 2.514]
    post_scores = [1.821, 2.763, 3.529, 3.396]
    x2 = np.arange(len(m_labels))
    b1 = ax2.bar(x2 - w / 2, pre_scores, w, label="Before Fix (v1, n=300)", color=C_LIGHT)
    b2 = ax2.bar(x2 + w / 2, post_scores, w, label="After Fix (v2, n=60)", color=C_BLUE)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_labels, fontsize=8.4)
    ax2.set_ylabel("Mean Judge Score (1 to 5)")
    ax2.set_title("Stage 4 Overall Score Before vs. After Fix")
    ax2.set_ylim(0, 4.4)
    ax2.grid(axis="y", alpha=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=True, edgecolor="#CCCCCC", fontsize=7.9, loc="upper left")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.07, f"{h:.2f}", ha="center", va="bottom", fontsize=7.4)

    fig.tight_layout(w_pad=2.2)
    p5 = FIG_COLOR / "fig5_bugfix_impact.png"
    fig.savefig(p5)
    plt.close(fig)
    paths["bugfix"] = p5

    # Figure 6: Stage 4 Rubric Dimensions & Urdu/English Breakdown
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.15))
    models4 = ["Base", "Instruct", "Direct SFT", "Qalam-0.5B"]
    fluency = [1.933, 3.050, 4.250, 4.083]
    accuracy = [1.483, 1.950, 2.500, 2.300]
    instruct = [1.317, 2.283, 2.517, 2.483]
    langcons = [2.550, 3.767, 4.850, 4.717]

    x = np.arange(len(models4))
    bw = 0.19
    ax1.bar(x - 1.5 * bw, fluency, bw, label="Fluency", color=C_BLUE)
    ax1.bar(x - 0.5 * bw, accuracy, bw, label="Accuracy", color=C_ORANGE)
    ax1.bar(x + 0.5 * bw, instruct, bw, label="Instruction", color=C_TEAL)
    ax1.bar(x + 1.5 * bw, langcons, bw, label="Lang. Consist.", color=C_RED)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models4, fontsize=8.4)
    ax1.set_ylabel("Mean Score (1 to 5)")
    ax1.set_title("Stage 4 Scores by Rubric Criterion (n=60)")
    ax1.set_ylim(0, 5.5)
    ax1.grid(axis="y", alpha=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(ncol=2, frameon=True, edgecolor="#CCCCCC", fontsize=7.6, loc="upper left")

    ur_scores = [1.333, 1.442, 2.908, 2.675]
    en_scores = [2.308, 4.083, 4.150, 4.117]
    w2 = 0.34
    u1 = ax2.bar(x - w2 / 2, ur_scores, w2, label="Urdu (n=30)", color=C_BLUE)
    e1 = ax2.bar(x + w2 / 2, en_scores, w2, label="English (n=30)", color=C_ORANGE)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models4, fontsize=8.4)
    ax2.set_ylabel("Mean Overall Score (1 to 5)")
    ax2.set_title("Urdu vs. English Overall Performance")
    ax2.set_ylim(0, 5.15)
    ax2.grid(axis="y", alpha=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=True, edgecolor="#CCCCCC", fontsize=8.0, loc="upper left")
    for bar in list(u1) + list(e1):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=7.4)

    fig.tight_layout(w_pad=2.2)
    p6 = FIG_COLOR / "fig6_stage4_rubric_lang.png"
    fig.savefig(p6)
    plt.close(fig)
    paths["stage4_rubric"] = p6

    # Figure 7: Stage 4 Task-Category Breakdown
    fig, ax = plt.subplots(figsize=(7.8, 2.95))
    tasks = ["Question Answering\n(n=20)", "Summarization\n(n=20)", "Translation\n(n=20)"]
    base_t = [2.513, 1.850, 1.100]
    inst_t = [3.188, 2.938, 2.163]
    dir_t = [3.550, 4.113, 2.925]
    qal_t = [3.375, 3.738, 3.075]

    xt = np.arange(len(tasks))
    tw = 0.19
    bars_all = [
        ax.bar(xt - 1.5 * tw, base_t, tw, label="Base", color=C_LIGHT),
        ax.bar(xt - 0.5 * tw, inst_t, tw, label="Instruct", color=C_SLATE),
        ax.bar(xt + 0.5 * tw, dir_t, tw, label="Direct SFT", color=C_ORANGE),
        ax.bar(xt + 1.5 * tw, qal_t, tw, label="Qalam-0.5B (CPT+SFT)", color=C_BLUE),
    ]
    ax.set_xticks(xt)
    ax.set_xticklabels(tasks, fontsize=8.6)
    ax.set_ylabel("Mean Overall Score (1 to 5)")
    ax.set_title("Stage 4 Mean Judge Score by Task Category (final_dev_60)")
    ax.set_ylim(0, 5.15)
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, frameon=True, edgecolor="#CCCCCC", fontsize=7.9, loc="upper right")
    for grp in bars_all:
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)

    fig.tight_layout()
    p7 = FIG_COLOR / "fig7_stage4_tasks.png"
    fig.savefig(p7)
    plt.close(fig)
    paths["stage4_tasks"] = p7

    return paths


def img_data_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html(figs: dict[str, Path], verified: dict) -> str:
    ci_i = verified["bootstrap_95ci"]["qalam_vs_instruct"]
    ci_b = verified["bootstrap_95ci"]["qalam_vs_base"]
    ci_d = verified["bootstrap_95ci"]["qalam_vs_direct_sft"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Qalam-0.5B — Project Technical Report (Group 01)</title>
<style>
  @page {{
    size: letter;
    margin: 0.72in 0.76in 0.76in 0.76in;
    @bottom-center {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: "Times New Roman", serif;
      font-size: 10pt;
      color: #444444;
    }}
  }}
  @page :first {{
    @bottom-center {{
      content: none;
    }}
  }}

  * {{
    box-sizing: border-box;
  }}

  body {{
    font-family: "Times New Roman", serif;
    font-size: 11pt;
    line-height: 1.38;
    color: #111111;
    margin: 0;
    padding: 0;
    background: #FFFFFF;
  }}

  /* ---------- PAGE 1: COVER & PROJECT INFO ---------- */
  .cover-page {{
    page-break-after: always;
    padding-top: 0;
  }}
  .cover-kicker {{
    text-align: center;
    font-size: 10pt;
    letter-spacing: 0.6px;
    text-transform: uppercase;
    color: #444444;
    margin-bottom: 3pt;
  }}
  .cover-group {{
    text-align: center;
    font-size: 17pt;
    font-weight: 700;
    margin: 2pt 0;
    color: #000000;
  }}
  .cover-title {{
    text-align: center;
    font-size: 14.5pt;
    font-weight: 700;
    margin: 0 0 4pt 0;
    color: #111111;
  }}
  .cover-sub {{
    text-align: center;
    font-size: 10.5pt;
    color: #333333;
    margin: 0 0 8pt 0;
  }}
  .cover-rule {{
    border: none;
    border-top: 1.3pt solid #111111;
    border-bottom: 0.5pt solid #777777;
    height: 3pt;
    margin: 0 0 9pt 0;
  }}
  .meta-strip {{
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 9pt;
    font-size: 9.5pt;
  }}
  .meta-strip td {{
    border: 0.6pt solid #888888;
    padding: 3.5pt 6.5pt;
    background: #F6F6F6;
  }}
  .cover-section-heading {{
    font-size: 12pt;
    font-weight: 700;
    color: #000000;
    margin: 8pt 0 4pt 0;
    page-break-after: avoid;
  }}

  /* ---------- MAIN REPORT HEADINGS (EXACT 14pt / 12pt / 11pt SPEC) ---------- */
  .paper-title {{
    text-align: center;
    font-size: 15.5pt;
    font-weight: 700;
    line-height: 1.25;
    margin: 0 0 11pt 0;
    color: #000000;
  }}
  h1 {{
    font-size: 14pt;
    font-weight: 700;
    color: #000000;
    margin: 13pt 0 5.5pt 0;
    padding-bottom: 2pt;
    border-bottom: 0.8pt solid #333333;
    page-break-after: avoid;
  }}
  h2 {{
    font-size: 12pt;
    font-weight: 700;
    color: #111111;
    margin: 10pt 0 4pt 0;
    page-break-after: avoid;
  }}
  .abstract-heading {{
    font-size: 12pt;
    font-weight: 700;
    margin: 4pt 0 4pt 0;
    color: #000000;
  }}

  p {{
    margin: 0 0 6.5pt 0;
    text-align: justify;
    hyphens: auto;
  }}
  ul {{
    margin: 3pt 0 7.5pt 0;
    padding-left: 17pt;
  }}
  li {{
    margin-bottom: 4pt;
    text-align: justify;
  }}

  code {{
    font-family: "Times New Roman", serif;
    font-style: italic;
    font-size: 10.5pt;
    background: #F3F3F3;
    padding: 0 2.5pt;
    border-radius: 2pt;
    color: #111111;
  }}
  .ur {{
    font-family: "Noto Naskh Arabic", "Times New Roman", serif;
    direction: rtl;
    unicode-bidi: embed;
    font-size: 10.5pt;
  }}
  a {{
    color: #111111;
    text-decoration: underline;
    text-underline-offset: 2px;
    overflow-wrap: break-word;
    word-wrap: break-word;
  }}

  /* ---------- BLACK & GREY ACADEMIC TABLES ---------- */
  .table-caption {{
    font-size: 11pt;
    font-weight: 700;
    color: #111111;
    margin: 9pt 0 3.5pt 0;
    page-break-after: avoid;
  }}
  table.academic {{
    width: 100%;
    border-collapse: collapse;
    margin: 0 0 9pt 0;
    font-size: 9.2pt;
    line-height: 1.3;
    page-break-inside: avoid;
  }}
  table.academic thead tr {{
    background: #EEEEEE;
    border-top: 1.2pt solid #111111;
    border-bottom: 0.9pt solid #111111;
  }}
  table.academic th {{
    text-align: left;
    font-weight: 700;
    padding: 4pt 5.5pt;
    border-left: 0.5pt solid #BBBBBB;
    border-right: 0.5pt solid #BBBBBB;
    color: #000000;
  }}
  table.academic td {{
    padding: 3.8pt 5.5pt;
    border: 0.5pt solid #BDBDBD;
    vertical-align: top;
    color: #111111;
  }}
  table.academic tbody tr:last-child {{
    border-bottom: 1.2pt solid #111111;
  }}
  table.academic tr.hl {{
    background: #F4F4F4;
    font-weight: 700;
  }}
  table.academic td.num, table.academic th.num {{
    text-align: center;
    white-space: nowrap;
  }}
  table.cover-table {{
    font-size: 8.5pt;
    line-height: 1.24;
    margin-bottom: 7pt;
  }}
  table.cover-table th, table.cover-table td {{
    padding: 3pt 5pt;
  }}

  /* ---------- FIGURES (11pt CAPTIONS) ---------- */
  .figure-block {{
    margin: 8pt 0 10pt 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .figure-block img {{
    max-width: 100%;
    max-height: 2.38in;
    width: auto;
    height: auto;
    border: 0.6pt solid #CCCCCC;
    padding: 2pt;
    background: #FFFFFF;
  }}
  .figure-caption {{
    font-size: 11pt;
    font-style: italic;
    color: #222222;
    margin-top: 4pt;
    text-align: justify;
    line-height: 1.3;
  }}

  /* ---------- SIMPLE GREY NOTE BOX ---------- */
  .note-box {{
    border-left: 2.5pt solid #333333;
    background: #F5F5F5;
    padding: 6.5pt 9.5pt;
    margin: 7pt 0 9pt 0;
    font-size: 10.6pt;
    line-height: 1.35;
    page-break-inside: avoid;
  }}

  /* ---------- REFERENCES (11pt) ---------- */
  ol.refs {{
    margin: 4pt 0 0 0;
    padding-left: 18pt;
    font-size: 11pt;
    line-height: 1.35;
  }}
  ol.refs li {{
    margin-bottom: 4.5pt;
    text-align: left;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: COVER & PROJECT INFO ==================== -->
<div class="cover-page">
  <div class="cover-kicker">School of Electrical Engineering and Computer Science (SEECS), NUST</div>
  <div class="cover-group">Large Language Models &ndash; Group 01</div>
  <div class="cover-title">Project Technical Report: Qalam-0.5B</div>
  <div class="cover-sub">Building a Bilingual (Urdu&ndash;English) Compact Language Model via Continual Pre-Training and Instruction Tuning</div>
  <hr class="cover-rule">

  <table class="meta-strip">
    <tr>
      <td><strong>Course:</strong> Large Language Models</td>
      <td><strong>Instructor:</strong> Ma&rsquo;am Naima Altaf</td>
      <td><strong>Date:</strong> 27 December 2026</td>
    </tr>
    <tr>
      <td><strong>Base Model:</strong> Qwen/Qwen2.5-0.5B (494M)</td>
      <td><strong>Department:</strong> SEECS, NUST</td>
      <td><strong>Group:</strong> Group 01</td>
    </tr>
  </table>

  <div class="cover-section-heading">Team Members and Contributions</div>
  <table class="academic cover-table">
    <thead>
      <tr>
        <th class="num" style="width: 5%;">#</th>
        <th style="width: 24%;">Name</th>
        <th class="num" style="width: 11%;">CMS ID</th>
        <th style="width: 60%;">Contribution</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="num">1</td>
        <td><strong>Furqan Ahmed Basra</strong></td>
        <td class="num">462974</td>
        <td>Project coordination, diagnosing and fixing the Stage 3 stop-token bug (<code>--train-chat-tokens</code>), executing Stage 4 LLM-as-a-Judge evaluation, publishing models to Hugging Face, building the Gradio bilingual demo, and compiling the report.</td>
      </tr>
      <tr>
        <td class="num">2</td>
        <td><strong>Adeel Hassan</strong></td>
        <td class="num">468032</td>
        <td>Auditing and cleaning the Urdu text corpus, streaming the FineWeb-Edu English replay buffer, constructing exact-token CPT mixes (Experiment 1 and 50M main mix), and running Stage 2 training.</td>
      </tr>
      <tr>
        <td class="num">3</td>
        <td><strong>Abdullah Asim</strong></td>
        <td class="num">455340</td>
        <td>Analyzing the Stage 2 Urdu/English mixing-ratio trade-off (Q1), measuring held-out Urdu and English perplexity, filtering the bilingual ChatML SFT dataset, and verifying Stage 3 runs.</td>
      </tr>
      <tr>
        <td class="num">4</td>
        <td><strong>Abdul Mueed Waheed</strong></td>
        <td class="num">465494</td>
        <td>Authoring and verifying the 60 bilingual Stage 4 prompts, running contamination checks, analyzing failure cases and bootstrap confidence intervals (Q2), and reviewing project documentation.</td>
      </tr>
    </tbody>
  </table>

  <div class="cover-section-heading">All Project Links and Hosted Deliverables</div>
  <table class="academic cover-table">
    <thead>
      <tr>
        <th style="width: 16%;">Category</th>
        <th style="width: 34%;">Description</th>
        <th style="width: 50%;">URL / Repository Path</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>GitHub Repo</strong></td>
        <td>Complete source code, notebooks, and demo</td>
        <td><a href="https://github.com/furqanahmadbasra/llm_project_sem7">https://github.com/furqanahmadbasra/llm_project_sem7</a></td>
      </tr>
      <tr class="hl">
        <td><strong>Main Model</strong></td>
        <td>Hugging Face: merged Qalam-0.5B (CPT + SFT)</td>
        <td><a href="https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft">https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft</a></td>
      </tr>
      <tr>
        <td><strong>CPT Model</strong></td>
        <td>Hugging Face: Stage 2 CPT (50M, 75/25)</td>
        <td><a href="https://huggingface.co/furqanahmadbasra/qalam-0.5b-cpt">https://huggingface.co/furqanahmadbasra/qalam-0.5b-cpt</a></td>
      </tr>
      <tr>
        <td><strong>Direct SFT</strong></td>
        <td>Hugging Face: Experiment 2 baseline (No CPT)</td>
        <td><a href="https://huggingface.co/furqanahmadbasra/qalam-0.5b-direct-sft">https://huggingface.co/furqanahmadbasra/qalam-0.5b-direct-sft</a></td>
      </tr>
      <tr>
        <td><strong>Live Demo</strong></td>
        <td>Gradio bilingual app (local CPU + Colab T4)</td>
        <td>app/demo.py &amp; notebooks/05_live_demo_colab.ipynb</td>
      </tr>
      <tr>
        <td><strong>Notebooks</strong></td>
        <td>Executed Colab runs (Stages 2, 3, and 4)</td>
        <td>notebooks/02_cpt_training_colab.ipynb, 03_sft_training_colab.ipynb, 04_evaluation_colab.ipynb</td>
      </tr>
      <tr>
        <td><strong>Saved Results</strong></td>
        <td>Archived logs, judge CSVs, and figures</td>
        <td>notebooks/runned_stages_all/ &amp; outputs/metrics/</td>
      </tr>
    </tbody>
  </table>
</div>

<!-- ==================== PAGE 2+: MAIN REPORT ==================== -->
<div class="paper-title">Building a Bilingual (Urdu&ndash;English) Compact Language Model via<br>Continual Pre-Training and Instruction Tuning</div>

<div class="abstract-heading">Abstract</div>
<p>
  Compact language models with fewer than one billion parameters can run directly on a standard laptop, yet they typically perform poorly in Urdu. Even the official instruction-tuned <strong>Qwen2.5-0.5B-Instruct</strong> model often switches into English or Persian when prompted in Urdu. In this project, we adapted the raw base model <strong>Qwen/Qwen2.5-0.5B</strong> (494M parameters) into <strong>Qalam-0.5B</strong>, a bilingual Urdu&ndash;English assistant, through a two-stage pipeline: Continual Pre-Training (CPT) to build strong Urdu language modeling without losing English capability, followed by Supervised Fine-Tuning (SFT) to teach conversational instruction following in both languages.
</p>
<p>
  Controlled 15M-token mixing experiments showed that a <strong>75% Urdu / 25% English</strong> ratio captured nearly all pure-Urdu perplexity gains with negligible English drift (+0.06%). Scaling that mix to 50M tokens lowered held-out Urdu perplexity by <strong>65.0%</strong> (12.602 to 4.412) while keeping English change to +1.85%. During Stage 3, we identified and resolved a base-model ChatML stop-token defect by unfreezing just two embedding rows (1,792 weights), reducing stray turn-ending artifacts from 68% to <strong>0%</strong> and raising clean stops to 98.3%. On a contamination-checked 60-prompt bilingual benchmark graded by <code>openai/gpt-oss-120b</code>, Qalam-0.5B scored <strong>3.396 out of 5</strong>, outperforming official Qwen2.5-0.5B-Instruct (2.763; 39 wins to 9 losses; 95% CI [+0.371, +0.904]) while preserving English quality (4.117 vs. 4.083). Compared with a Direct SFT baseline (3.529; statistically tied overall), Qalam-0.5B achieved 45.0% lower Urdu perplexity and ranked first among all four models on Translation (3.075). All three merged models are publicly hosted on Hugging Face alongside an interactive Gradio demo.
</p>

<h1>1. Project Goal and Pipeline Overview</h1>
<p>
  The central objective of this project was to convert a small, general-purpose base model (<code>Qwen/Qwen2.5-0.5B</code>) into a dependable Urdu&ndash;English assistant while systematically investigating two core research questions:
</p>
<ul>
  <li><strong>Research Question 1 (Q1):</strong> During continual pre-training, does increasing the proportion of Urdu data improve Urdu fluency at the expense of English performance?</li>
  <li><strong>Research Question 2 (Q2):</strong> Does continual pre-training followed by instruction tuning (<strong>CPT + SFT</strong>) yield a stronger bilingual assistant than applying instruction tuning directly to the base model (<strong>Direct SFT</strong>)?</li>
</ul>
<p>
  To answer both questions rigorously, we structured the project into four connected stages. Stage 1 prepared clean Urdu and English corpora measured by exact token counts. Stage 2 tested three Urdu/English mixing ratios at a matched 15M-token budget and scaled the best mix to 50M tokens. Stage 3 trained both CPT+SFT and Direct SFT under identical chat settings and resolved the base-model stop-token bug. Finally, Stage 4 evaluated all four models on the same 60 bilingual prompts, audited failure cases, published the merged checkpoints, and deployed an interactive bilingual demo.
</p>

<h1>2. Stage 1: Data Curation and Preparation</h1>
<p>
  Reliable bilingual adaptation depends on clean text and accurate language proportions. We started from our Urdu text splits from Assignment 1 (1,912 MB of training data) and audited them using Qwen2.5&rsquo;s native 151,665-token vocabulary. This inspection highlighted two practical requirements that shaped our preprocessing pipeline.
</p>
<p>
  First, we constructed every mixing ratio by <em>exact Qwen2.5 token count</em> rather than document count or file size. Because Urdu averages <strong>3.12 Qwen2.5 tokens per word</strong> compared with roughly 1.32 tokens per word in English, mixing by document count would silently distort the effective training ratio. Second, scanning 50,000 Urdu training documents revealed residual HTML tags, control characters, very short fragments (under 150 characters), and boilerplate Wikipedia city stubs. Our normalization script (<code>src/preprocess/normalize.py</code>) removed these artifacts while preserving zero-width non-joiners (ZWNJ) essential for proper Urdu Nastaliq rendering.
</p>
<p>
  To prevent catastrophic forgetting of English during Urdu pre-training, we streamed clean educational English articles from <code>HuggingFaceFW/fineweb-edu</code> to assemble a 25M-token training replay pool and a strictly separate 500K-token English validation set. Using fixed seed 42, we created three matched 15M-token mixes for Q1 (100/0, 75/25, and 50/50 Urdu/English) and one 50M-token main CPT mix (75/25). For Stage 3 instruction tuning, we paired 15,000 filtered Urdu conversations from <code>large-traversaal/urdu-instruct</code> with 15,000 English conversations from <code>yahma/alpaca-cleaned</code>, formatted them in Qwen2.5 ChatML, and split them 95/5 into 28,500 training rows and 1,500 validation rows. During manual spot checks, we noted that a subset of <code>urdu-instruct</code> rows contained English <code>Reasoning:</code> prefixes and lacked clean parallel EN&harr;UR translation pairs; as discussed in Section 6, both properties later appeared in our Stage 4 error analysis.
</p>
<p>
  Table 1 summarizes the exact document counts, token budgets, and language shares across all curated Stage 1 datasets, and Figure 1 visualizes the CPT token mixes alongside the task composition of the Urdu SFT set.
</p>

<div class="table-caption">Table 1. Summary of curated Stage 1 datasets for CPT ablations, Main CPT, and bilingual SFT (seed = 42).</div>
<table class="academic">
  <thead>
    <tr>
      <th style="width: 24%;">Dataset File</th>
      <th style="width: 25%;">Purpose</th>
      <th class="num" style="width: 19%;">Documents / Rows</th>
      <th class="num" style="width: 16%;">Exact Tokens</th>
      <th class="num" style="width: 16%;">UR / EN Share</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>val_ur.jsonl / test_ur.jsonl</td>
      <td>Held-out Urdu Val &amp; Test PPL</td>
      <td class="num">558 / 514 docs</td>
      <td class="num">503,264 / 500,352</td>
      <td class="num">100% / 0%</td>
    </tr>
    <tr>
      <td>val_en.jsonl</td>
      <td>Held-out English Val PPL</td>
      <td class="num">591 docs</td>
      <td class="num">500,143</td>
      <td class="num">0% / 100%</td>
    </tr>
    <tr>
      <td>exp1_ur100_en0_15m</td>
      <td>Exp 1A (Pure Urdu, no replay)</td>
      <td class="num">16,066 UR / 0 EN</td>
      <td class="num">15,004,083</td>
      <td class="num">100.0% / 0.0%</td>
    </tr>
    <tr>
      <td>exp1_ur75_en25_15m</td>
      <td>Exp 1B (75/25 replay test)</td>
      <td class="num">12,080 UR / 4,039 EN</td>
      <td class="num">15,000,470</td>
      <td class="num">75.0% / 25.0%</td>
    </tr>
    <tr>
      <td>exp1_ur50_en50_15m</td>
      <td>Exp 1C (50/50 replay test)</td>
      <td class="num">7,974 UR / 8,406 EN</td>
      <td class="num">15,000,875</td>
      <td class="num">50.0% / 50.0%</td>
    </tr>
    <tr class="hl">
      <td>cpt_main_ur75_en25_50m</td>
      <td>Main CPT training corpus</td>
      <td class="num">39,717 UR / 14,055 EN</td>
      <td class="num">50,006,494</td>
      <td class="num">75.0% / 25.0%</td>
    </tr>
    <tr>
      <td>sft_train / sft_val</td>
      <td>Bilingual ChatML SFT</td>
      <td class="num">28,500 / 1,500 rows</td>
      <td class="num">5.05M / 264K</td>
      <td class="num">50.0% / 50.0%</td>
    </tr>
  </tbody>
</table>

<div class="figure-block">
  <img src="{img_data_uri(figs['stage1'])}" alt="Stage 1 CPT token mixes and Urdu SFT breakdown">
  <div class="figure-caption">Figure 1. Stage 1 data composition: exact Qwen2.5 token budgets across the four CPT mixes (left) and task distribution across the 15,000 filtered Urdu SFT conversations (right).</div>
</div>

<h1>3. Stage 2: Continual Pre-Training (CPT) and Research Question 1</h1>
<p>
  With the curated corpora ready, Stage 2 adapted base <code>Qwen/Qwen2.5-0.5B</code> via next-token prediction on packed 1,024-token sequences separated by <code>&lt;|endoftext|&gt;</code>. Rather than updating all 494M weights, we applied LoRA (<em>r</em> = 32, &alpha; = 64, dropout = 0.05) to all seven linear projections (<code>q, k, v, o, gate, up, down</code>), updating 17.60M trainable parameters (3.44% of the wrapped model). Every experiment held optimization settings constant: effective batch size 32 (32,768 tokens per step), AdamW, peak learning rate 2&times;10<sup>&minus;4</sup>, cosine decay with 5% linear warmup, weight decay 0.01, and seed 42. All three Experiment 1 mixes ran for an identical 458 steps (15M tokens) to isolate the mixing ratio cleanly. We then scaled the winning 75/25 configuration to 1,526 steps (50M tokens, 151.2 minutes on a Colab L4 GPU in <code>bf16</code>) with zero NaN windows.
</p>
<p>
  Figure 2 compares the recorded Colab training and validation loss curves for the pure-Urdu ablation (Exp 1A, 100/0) and the 50M-token Main CPT run (75/25). When English replay is omitted completely, English validation loss climbs steadily throughout training; with 25% English replay, Urdu validation loss drops smoothly while English validation loss stays flat.
</p>

<div class="figure-block">
  <img src="{img_data_uri(figs['cpt_loss'])}" alt="Actual Colab Stage 2 CPT loss curves">
  <div class="figure-caption">Figure 2. Actual Stage 2 training and validation loss curves recorded in Colab: Exp 1A (100% Urdu, 15M tokens, left) exhibits steadily rising English validation loss, whereas Main CPT (75% Urdu / 25% English, 50M tokens, right) lowers Urdu loss steeply while holding English validation loss stable.</div>
</div>

<h2>3.1 Answer to Q1: Does More Urdu Data Hurt English?</h2>
<p>
  <strong>Yes, when English replay is removed entirely.</strong> Table 2 reports held-out perplexity (lower is better) measured with a 1,024-token sliding window (stride 512) over our frozen 500K-token Urdu and English splits, and Figure 3 plots both absolute perplexity and percentage change from the base model.
</p>
<ul>
  <li><strong>Monotonic Urdu improvement:</strong> Across the matched 15M-token runs, raising the Urdu share steadily lowered held-out Urdu validation perplexity from 12.602 (Base) to 5.934 (50/50), 5.591 (75/25), and 5.347 (100/0).</li>
  <li><strong>Catastrophic English forgetting at 100/0:</strong> Dropping English replay pushed English validation perplexity up by <strong>+8.73%</strong> (13.453 to 14.627), degrading English language modeling even below official Qwen2.5-0.5B-Instruct (14.513).</li>
  <li><strong>Optimal balance at 75/25:</strong> The 75% Urdu / 25% English mix captured 96.6% of the pure-Urdu perplexity drop while shifting English perplexity by only <strong>+0.06%</strong> (13.453 to 13.461). Scaling this mix to 50M tokens reduced Urdu validation perplexity to <strong>4.412 (&minus;65.0%)</strong> and held-out Urdu test perplexity to <strong>4.482 (&minus;63.3%)</strong> with just +1.85% English drift (13.702).</li>
</ul>

<div class="table-caption">Table 2. Stage 2 held-out perplexity across Base, Instruct, matched 15M-token mixes, and the 50M-token Main CPT model (lower is better).</div>
<table class="academic">
  <thead>
    <tr>
      <th style="width: 26%;">Model / Run</th>
      <th class="num" style="width: 9%;">Tokens</th>
      <th class="num" style="width: 8%;">Steps</th>
      <th class="num" style="width: 14%;">Urdu Val PPL</th>
      <th class="num" style="width: 14%;">Urdu Test PPL</th>
      <th class="num" style="width: 14%;">EN Val PPL</th>
      <th class="num" style="width: 15%;">&Delta; UR / &Delta; EN</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Qwen2.5-0.5B (Base)</td>
      <td class="num">0</td>
      <td class="num">&mdash;</td>
      <td class="num">12.602</td>
      <td class="num">12.202</td>
      <td class="num">13.453</td>
      <td class="num">0.0% / 0.0%</td>
    </tr>
    <tr>
      <td>Qwen2.5-0.5B-Instruct</td>
      <td class="num">0</td>
      <td class="num">&mdash;</td>
      <td class="num">13.655</td>
      <td class="num">13.191</td>
      <td class="num">14.513</td>
      <td class="num">+8.4% / +7.9%</td>
    </tr>
    <tr>
      <td>Exp 1C (50% UR / 50% EN)</td>
      <td class="num">15M</td>
      <td class="num">458</td>
      <td class="num">5.934</td>
      <td class="num">5.964</td>
      <td class="num">13.342</td>
      <td class="num">&minus;52.9% / &minus;0.8%</td>
    </tr>
    <tr>
      <td>Exp 1B (75% UR / 25% EN)</td>
      <td class="num">15M</td>
      <td class="num">458</td>
      <td class="num">5.591</td>
      <td class="num">5.630</td>
      <td class="num">13.461</td>
      <td class="num">&minus;55.6% / +0.1%</td>
    </tr>
    <tr>
      <td>Exp 1A (100% UR / 0% EN)</td>
      <td class="num">15M</td>
      <td class="num">458</td>
      <td class="num">5.347</td>
      <td class="num">5.382</td>
      <td class="num">14.627</td>
      <td class="num">&minus;57.6% / +8.7%</td>
    </tr>
    <tr class="hl">
      <td>Main CPT (75% UR / 25% EN)</td>
      <td class="num">50M</td>
      <td class="num">1,526</td>
      <td class="num">4.412</td>
      <td class="num">4.482</td>
      <td class="num">13.702</td>
      <td class="num">&minus;65.0% / +1.9%</td>
    </tr>
  </tbody>
</table>

<div class="figure-block">
  <img src="{img_data_uri(figs['cpt_ppl'])}" alt="Held-out Urdu and English perplexity comparison">
  <div class="figure-caption">Figure 3. Held-out Urdu and English validation perplexity (left) and relative percentage change from Base (right). Removing English replay at 100/0 degrades English by +8.7%, while 75/25 scales cleanly to 50M tokens.</div>
</div>

<h1>4. Stage 3: Supervised Fine-Tuning (SFT) and the Stop-Token Fix</h1>
<p>
  Although continual pre-training strongly improved Urdu language modeling, a base or CPT model still only continues raw text rather than following user instructions. In Stage 3, we trained two conversational assistants using the exact same 28,500 bilingual ChatML conversations, seed (42), and hyperparameters (2 epochs, 1,782 optimizer steps, effective batch size 32, max length 1,024, peak lr 2&times;10<sup>&minus;4</sup>, LoRA <em>r</em> = 32, &alpha; = 64, and assistant-only loss):
</p>
<ul>
  <li><strong>Qalam-0.5B (CPT + SFT):</strong> Initialized from our merged Stage 2 Main CPT checkpoint (50M tokens, 75/25).</li>
  <li><strong>Direct SFT (Experiment 2 Baseline):</strong> Initialized directly from untouched base <code>Qwen/Qwen2.5-0.5B</code> without CPT.</li>
</ul>

<h2>4.1 Diagnosing and Resolving the Base-Model Stop-Token Bug</h2>
<p>
  Evaluating our initial Stage 3 run (v1) revealed an unexpected failure shared by both models: although their Urdu and English prose was readable, they rarely stopped cleanly on <code>&lt;|im_end|&gt;</code>. On a 50-prompt diagnostic test, 68% of CPT+SFT replies and 72% of Direct SFT replies ended with a stray token such as <code>FilterWhere</code>, Korean <code>&#54638;</code>, or <code>norge</code>, and 56.7% of replies hit the 256-token cutoff on a pre-fix 300-prompt benchmark.
</p>
<p>
  Inspecting the tied output embedding matrix (<code>lm_head.weight</code>) identified the exact root cause. Because <code>Qwen2.5-0.5B</code> is a raw pre-trained base model, its ChatML turn markers <code>&lt;|im_start|&gt;</code> (151644) and <code>&lt;|im_end|&gt;</code> (151645) were never updated during pre-training. Consequently, <strong>2,256 vocabulary rows</strong> shared a cosine similarity above 0.9999 with <code>&lt;|im_end|&gt;</code>. Because standard LoRA freezes the embedding table, probability mass split evenly across all 2,256 identical rows whenever the model attempted to end its turn, allowing arbitrary twin tokens to win greedy decoding.
</p>
<div class="note-box">
  <strong>Resolution (<code>--train-chat-tokens</code>):</strong> Rather than unfreezing the full 136M-parameter embedding matrix, we passed <code>trainable_token_indices=[151644, 151645]</code> to PEFT so only the two ChatML boundary rows received gradients (2 &times; 896 = <strong>1,792 extra weights</strong>, or 0.00035% of the model). We also subclassed <code>SafeSFTTrainer</code> to avoid a TRL fused-head wrapper conflict. After retraining both v2 runs on a Colab A100 (~24 minutes per model), <code>&lt;|im_end|&gt;</code> near-duplicates dropped from <strong>2,256 to 1</strong>, SFT Urdu validation loss fell from 0.8904 to <strong>0.6084</strong>, and 50-prompt stray artifacts dropped from 68%/72% to <strong>0%/0%</strong>.
</div>
<p>
  Figure 4 shows the smooth v2 SFT loss curves for both models, where Qalam-0.5B consistently maintains lower Urdu validation loss than Direct SFT (0.6084 vs. 0.6784). Table 3 and Figure 5 quantify the dramatic before-and-after impact of the stop-token fix on both generation cleanliness and Stage 4 judge scores.
</p>

<div class="figure-block">
  <img src="{img_data_uri(figs['sft_loss'])}" alt="Stage 3 v2 SFT training and validation loss curves">
  <div class="figure-caption">Figure 4. Actual Stage 3 v2 SFT loss curves with --train-chat-tokens: Qalam-0.5B (CPT+SFT, left) converges to 0.6084 Urdu validation loss, staying below Direct SFT (right, 0.6784) across all 1,782 steps.</div>
</div>

<div class="table-caption">Table 3. Qalam-0.5B generation health and judge performance before vs. after fixing the &lt;|im_end|&gt; stop token.</div>
<table class="academic">
  <thead>
    <tr>
      <th style="width: 36%;">Metric (Qalam-0.5B CPT + SFT)</th>
      <th class="num" style="width: 21%;">Before Fix v1 (n=300)</th>
      <th class="num" style="width: 21%;">After Fix v2 (n=60)</th>
      <th style="width: 22%;">Outcome</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>&lt;|im_end|&gt; twin rows in embedding table</td>
      <td class="num">2,256</td>
      <td class="num">1</td>
      <td>Resolved at weight level</td>
    </tr>
    <tr>
      <td>SFT Urdu / English validation loss</td>
      <td class="num">0.8904 / 1.3414</td>
      <td class="num">0.6084 / 1.1233</td>
      <td>&minus;0.282 / &minus;0.218 lower</td>
    </tr>
    <tr>
      <td>Clean stops / Token-limit cutoffs</td>
      <td class="num">0.0% / 56.7%</td>
      <td class="num">98.3% / 1.7%</td>
      <td>+98.3% clean stops</td>
    </tr>
    <tr>
      <td>Stray artifacts (FilterWhere, &#54638;, U+FFFD)</td>
      <td class="num">36.7% (110/300)</td>
      <td class="num">0.0% (0/60)</td>
      <td>100% eliminated</td>
    </tr>
    <tr class="hl">
      <td>Overall Judge Score (margin vs. Instruct)</td>
      <td class="num">2.514 (&minus;0.209)</td>
      <td class="num">3.396 (+0.633)</td>
      <td>Flipped Loss &rarr; Win</td>
    </tr>
  </tbody>
</table>

<div class="figure-block">
  <img src="{img_data_uri(figs['bugfix'])}" alt="Turn-ending failure rates and judge score jump after stop-token fix">
  <div class="figure-caption">Figure 5. Quantitative effect of --train-chat-tokens: stray turn endings and token-limit cutoffs drop to near zero (left), lifting both adapted models well above official Qwen2.5-0.5B-Instruct on Stage 4 evaluation (right).</div>
</div>

<h1>5. Stage 4: Evaluation Results and Research Question 2</h1>
<p>
  With both v2 models stopping cleanly, Stage 4 benchmarked all four models&mdash;<strong>Base</strong>, <strong>Qwen2.5-0.5B-Instruct</strong>, <strong>Direct SFT (v2)</strong>, and <strong>Qalam-0.5B (v2)</strong>&mdash;on a curated, contamination-checked set of 60 bilingual prompts (<code>development.jsonl</code>: 20 Question Answering, 20 Summarization, and 20 Translation; 30 expecting Urdu output and 30 expecting English output). Automated n-gram checks confirmed zero 12-word overlap against any training file. All four models generated answers using identical greedy decoding (<code>do_sample=False</code>, <code>max_new_tokens=512</code>), and all 240 replies were scored from 1 to 5 by <code>openai/gpt-oss-120b</code> (Groq, temperature 0) across Fluency, Accuracy, Instruction Following, and Language Consistency.
</p>

<h2>5.1 Main Benchmark Results</h2>
<p>
  Tables 4 through 6 present the overall rubric scores, task-by-language breakdown, and paired statistical tests (10,000-resample 95% bootstrap confidence intervals), while Figure 6 illustrates the rubric and language gaps visually. Both adapted models outperformed Base (1.821) and official Qwen2.5-0.5B-Instruct (2.763) by a substantial margin. Qalam-0.5B beat official Instruct on <strong>39 out of 60 prompts</strong> with only 9 losses (mean gain +0.633, 95% CI [+0.371, +0.904]). On Urdu prompts, Qalam-0.5B nearly doubled Instruct&rsquo;s mean score (2.675 vs. 1.442), while on English prompts it matched and slightly exceeded Instruct (4.117 vs. 4.083), confirming zero English forgetting.
</p>

<div class="table-caption">Table 4. Stage 4 master LLM-as-a-Judge results (final_dev_60, n = 60 prompts &times; 4 models = 240 replies, 1&ndash;5 scale).</div>
<table class="academic">
  <thead>
    <tr>
      <th style="width: 24%;">Model</th>
      <th class="num" style="width: 10%;">Fluency</th>
      <th class="num" style="width: 10%;">Accuracy</th>
      <th class="num" style="width: 11%;">Instruction</th>
      <th class="num" style="width: 12%;">Lang. Cons.</th>
      <th class="num" style="width: 11%;">Urdu (30)</th>
      <th class="num" style="width: 11%;">English (30)</th>
      <th class="num" style="width: 11%;">Overall</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Qwen2.5-0.5B (Base)</td>
      <td class="num">1.933</td>
      <td class="num">1.483</td>
      <td class="num">1.317</td>
      <td class="num">2.550</td>
      <td class="num">1.333</td>
      <td class="num">2.308</td>
      <td class="num">1.821</td>
    </tr>
    <tr>
      <td>Qwen2.5-0.5B-Instruct</td>
      <td class="num">3.050</td>
      <td class="num">1.950</td>
      <td class="num">2.283</td>
      <td class="num">3.767</td>
      <td class="num">1.442</td>
      <td class="num">4.083</td>
      <td class="num">2.763</td>
    </tr>
    <tr>
      <td>Direct SFT (No CPT, Exp 2)</td>
      <td class="num">4.250</td>
      <td class="num">2.500</td>
      <td class="num">2.517</td>
      <td class="num">4.850</td>
      <td class="num">2.908</td>
      <td class="num">4.150</td>
      <td class="num">3.529</td>
    </tr>
    <tr class="hl">
      <td>Qalam-0.5B (CPT + SFT)</td>
      <td class="num">4.083</td>
      <td class="num">2.300</td>
      <td class="num">2.483</td>
      <td class="num">4.717</td>
      <td class="num">2.675</td>
      <td class="num">4.117</td>
      <td class="num">3.396</td>
    </tr>
  </tbody>
</table>

<div class="table-caption">Table 5. Mean judge score (1&ndash;5) by task category and target output language (10 prompts per cell).</div>
<table class="academic">
  <thead>
    <tr>
      <th style="width: 24%;">Model</th>
      <th class="num">QA (EN)</th>
      <th class="num">QA (UR)</th>
      <th class="num">Summ. (EN)</th>
      <th class="num">Summ. (UR)</th>
      <th class="num">Transl. (UR&rarr;EN)</th>
      <th class="num">Transl. (EN&rarr;UR)</th>
      <th class="num">Overall</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Base</td>
      <td class="num">3.700</td>
      <td class="num">1.325</td>
      <td class="num">2.225</td>
      <td class="num">1.475</td>
      <td class="num">1.000</td>
      <td class="num">1.200</td>
      <td class="num">1.821</td>
    </tr>
    <tr>
      <td>Instruct</td>
      <td class="num">4.575</td>
      <td class="num">1.800</td>
      <td class="num">4.725</td>
      <td class="num">1.150</td>
      <td class="num">2.950</td>
      <td class="num">1.375</td>
      <td class="num">2.763</td>
    </tr>
    <tr>
      <td>Direct SFT</td>
      <td class="num">4.450</td>
      <td class="num">2.650</td>
      <td class="num">4.675</td>
      <td class="num">3.550</td>
      <td class="num">3.325</td>
      <td class="num">2.525</td>
      <td class="num">3.529</td>
    </tr>
    <tr class="hl">
      <td>Qalam-0.5B (CPT + SFT)</td>
      <td class="num">4.225</td>
      <td class="num">2.525</td>
      <td class="num">4.625</td>
      <td class="num">2.850</td>
      <td class="num">3.500</td>
      <td class="num">2.650</td>
      <td class="num">3.396</td>
    </tr>
  </tbody>
</table>

<div class="table-caption">Table 6. Paired head-to-head statistical tests (10,000-resample 95% bootstrap confidence intervals, n = 60).</div>
<table class="academic">
  <thead>
    <tr>
      <th style="width: 26%;">Comparison (A vs. B)</th>
      <th class="num" style="width: 14%;">Mean Diff</th>
      <th class="num" style="width: 20%;">95% Bootstrap CI</th>
      <th class="num" style="width: 16%;">Win / Tie / Loss</th>
      <th style="width: 24%;">Statistical Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Qalam-0.5B vs. Base</td>
      <td class="num">{ci_b['mean_diff']:+.3f}</td>
      <td class="num">[{ci_b['ci95_low']:+.3f}, {ci_b['ci95_high']:+.3f}]</td>
      <td class="num">{ci_b['wins']} / {ci_b['ties']} / {ci_b['losses']}</td>
      <td>Significant win for Qalam-0.5B</td>
    </tr>
    <tr class="hl">
      <td>Qalam-0.5B vs. Instruct</td>
      <td class="num">{ci_i['mean_diff']:+.3f}</td>
      <td class="num">[{ci_i['ci95_low']:+.3f}, {ci_i['ci95_high']:+.3f}]</td>
      <td class="num">{ci_i['wins']} / {ci_i['ties']} / {ci_i['losses']}</td>
      <td>Significant win for Qalam-0.5B</td>
    </tr>
    <tr>
      <td>Qalam-0.5B vs. Direct SFT</td>
      <td class="num">{ci_d['mean_diff']:+.3f}</td>
      <td class="num">[{ci_d['ci95_low']:+.3f}, {ci_d['ci95_high']:+.3f}]</td>
      <td class="num">{ci_d['wins']} / {ci_d['ties']} / {ci_d['losses']}</td>
      <td>Statistically tied (CI crosses 0)</td>
    </tr>
  </tbody>
</table>

<div class="figure-block">
  <img src="{img_data_uri(figs['stage4_rubric'])}" alt="Stage 4 rubric criteria and language comparison">
  <div class="figure-caption">Figure 6. Stage 4 scores by rubric dimension (left) and by output language (right). Both adapted models reach 4.72&ndash;4.85 on Language Consistency and match official Instruct on English while nearly doubling it on Urdu.</div>
</div>

<h2>5.2 Answer to Q2: Does CPT + SFT Beat Direct SFT?</h2>
<p>
  Comparing Qalam-0.5B directly against Direct SFT shows a clear split between underlying language modeling and short-form chat scoring.
</p>
<ul>
  <li><strong>Where CPT + SFT wins clearly:</strong> Even after SFT, Qalam-0.5B retains <strong>45.0% lower Urdu perplexity</strong> than Direct SFT (5.496 vs. 9.999 on validation; 5.490 vs. 9.604 on test), achieves lower SFT Urdu validation loss (0.6084 vs. 0.6784), and ranks <strong>first among all four models on Translation</strong> in both directions (3.075 vs. 2.925 overall, as shown in Figure 7). Exposure to 37.5M Urdu CPT tokens directly strengthened its recognition of Pakistani entities and everyday Urdu expressions.</li>
  <li><strong>Why overall 60-prompt judge means are statistically tied:</strong> Direct SFT averaged 3.529 versus 3.396 for Qalam-0.5B, but the 95% bootstrap confidence interval ([&minus;0.354, +0.075]) crosses zero, indicating no statistically significant overall gap. Nearly half of that &minus;0.133 difference came from just two Urdu summarization prompts (<code>qalam_sum_ur_08</code> and <code>09</code>) where Qalam-0.5B echoed noisy <code>Reasoning:</code> headers from <code>urdu-instruct</code>. Excluding those two formatting slips, both models score virtually identically (3.47 vs. 3.51) while CPT+SFT preserves its strong perplexity and translation edge.</li>
</ul>

<div class="figure-block">
  <img src="{img_data_uri(figs['stage4_tasks'])}" alt="Stage 4 mean score by task category">
  <div class="figure-caption">Figure 7. Stage 4 mean judge scores by task category. Both adapted models outperform official Instruct across all three tasks, with Qalam-0.5B leading every model on bilingual Translation (3.075).</div>
</div>

<h1>6. Failure-Case Analysis</h1>
<p>
  Average scores alone cannot explain how a model behaves in practice. Inspecting all 240 graded responses highlighted both the concrete gains of our pipeline and the honest boundaries of a 0.5B-parameter architecture:
</p>
<ul>
  <li><strong>Reliable Urdu script consistency (30/30 prompts):</strong> Official Qwen2.5-0.5B-Instruct broke into English or Persian on 10 of the 30 Urdu prompts (for example, answering an Urdu summary prompt with <em>&ldquo;Here&rsquo;s my response in English...&rdquo;</em>) and scored Accuracy = 1 on all 30 Urdu prompts. By contrast, Qalam-0.5B responded in proper Urdu script on all 30 Urdu prompts.</li>
  <li><strong>Stronger Urdu-to-English translation:</strong> Qalam-0.5B earned 5.0/5 on <code>qalam_tr_ur_en_05</code> and 4.75/5 on <code>qalam_tr_ur_en_09</code>, keeping Lahore and Multan intact where Direct SFT mistranslated Multan as <em>&ldquo;Kalyan.&rdquo;</em> On <code>qalam_tr_ur_en_01</code>, it translated <span class="ur">ریل گاڑی</span> accurately as <em>&ldquo;train,&rdquo;</em> whereas official Instruct replied <em>&ldquo;Bye for now.&rdquo;</em></li>
  <li><strong>Factual limits of 0.5B scale in Urdu QA:</strong> On <code>qalam_qa_ur_01</code>, Qalam-0.5B generated fluent Urdu (<span class="ur">لاہور پاکستان کے صوبہ لاہور میں ہے</span>) instead of naming Punjab, even though it answered the identical English question correctly. Across 30 Urdu prompts, Accuracy &ge; 3 was achieved on 4/30 by Qalam-0.5B and 5/30 by Direct SFT, compared with 0/30 for both Base and Instruct.</li>
  <li><strong>English-to-Urdu translation meaning drift:</strong> Although Qalam-0.5B produced well-formed Urdu script on all 10 EN&rarr;UR prompts, all 10 received Accuracy = 1 due to meaning drift, reflecting the shortage of clean parallel EN&harr;UR sentence pairs in <code>urdu-instruct</code>.</li>
  <li><strong>SFT template leakage:</strong> On 6 of 30 Urdu prompts (including <code>qalam_sum_ur_08</code>, the sole Qalam-0.5B reply to hit the 512-token limit), the model emitted literal <code>Reasoning:</code> prefixes inherited from noisy training rows in <code>urdu-instruct</code>.</li>
</ul>

<h1>7. Limitations</h1>
<p>
  Several practical boundaries should be kept in mind when interpreting these results. All experiments used a single training seed (42), a compact 0.5B backbone, and 50M CPT tokens. Because CPT+SFT received more total training compute than Direct SFT, Q2 evaluates two complete adaptation pipelines rather than equal compute budgets. The post-fix evaluation spans 60 prompts graded by a single LLM judge (<code>openai/gpt-oss-120b</code>); while exact 12-word overlap checks ruled out verbatim data leakage, semantic overlap was not measured. Finally, noisy formatting in <code>urdu-instruct</code> and the absence of dedicated parallel EN&harr;UR translation pairs constrained Urdu QA accuracy and EN&rarr;UR translation fidelity.
</p>

<h1>8. Model Hosting and Interactive Deployment</h1>
<p>
  To make our work directly usable and reproducible, all three merged checkpoints (~942 MB <code>bfloat16</code> safetensors each, complete with tokenizer files, chat template, and reviewed model cards) are publicly hosted under <code>huggingface.co/furqanahmadbasra</code>: <code>qalam-0.5b-sft</code>, <code>qalam-0.5b-cpt</code>, and <code>qalam-0.5b-direct-sft</code>. Downloading and running <code>qalam-0.5b-sft</code> directly from Hugging Face on a laptop CPU translated <span class="ur">محنت کامیابی کی کنجی ہے۔</span> cleanly to <em>&ldquo;Hard work is the key to success.&rdquo;</em> in 3.7 seconds with zero stray tokens.
</p>
<p>
  Alongside the hosted weights, we built a modular four-tab Gradio 5.50 application under <code>app/</code>. The <strong>Chat</strong> tab provides token-by-token streaming, automatic right-to-left Urdu rendering, starter prompts, and decoding controls. The <strong>Compare</strong> tab streams any two models side by side in concurrent threads; during local testing, we resolved a PyTorch meta-tensor loading race by wrapping <code>from_pretrained()</code> in a lightweight <code>_load_lock</code> while keeping generation fully parallel. The <strong>Evaluation</strong> tab displays our verified Stage 2&ndash;4 tables and charts, and the <strong>Download Models</strong> tab supports one-click offline caching. Because Hugging Face Spaces now requires a paid PRO plan for CPU Gradio Spaces (HTTP 402), we provide both full offline local execution (<code>python -m app.demo --preload</code>) and free Colab T4 GPU hosting via <code>notebooks/05_live_demo_colab.ipynb</code> with a public <code>--share</code> URL.
</p>

<h1>9. Conclusion and Next Steps</h1>
<p>
  This project demonstrated that a compact 0.5B base model can be adapted into a capable bilingual Urdu&ndash;English assistant using modest compute when data mixing and chat-token training are handled carefully. Exact-token CPT at a 75/25 Urdu/English ratio lowered held-out Urdu perplexity by 65.0% (12.602 to 4.412) with only +1.85% English drift. Unfreezing just two ChatML boundary token rows (1,792 weights) completely eliminated base-model stop-token failures, lifting clean stops to 98.3% and earning Qalam-0.5B a statistically significant 39&ndash;9 victory over official Qwen2.5-0.5B-Instruct (3.396 vs. 2.763) with zero English forgetting. Relative to Direct SFT, CPT+SFT delivered 45.0% lower Urdu perplexity and the highest Translation score among all four models. Natural next steps include cleaning <code>urdu-instruct</code>, adding 15K&ndash;25K parallel EN&harr;UR translation pairs, evaluating across multiple seeds, and scaling this verified pipeline to Qwen2.5-1.5B or 3B.
</p>

<h1>10. References</h1>
<ol class="refs">
  <li>Qwen Team. (2024). <em>Qwen2.5 Technical Report</em>. Alibaba Cloud. <a href="https://qwenlm.github.io/blog/qwen2.5/">https://qwenlm.github.io/blog/qwen2.5/</a></li>
  <li>Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., &amp; Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. <em>ICLR 2022</em>. <a href="https://arxiv.org/abs/2106.09685">https://arxiv.org/abs/2106.09685</a></li>
  <li>Penedo, G., Kydl&iacute;&#269;ek, H., Lozhkov, A., Mitchell, M., Raffel, C., von Werra, L., &amp; Wolf, T. (2024). FineWeb-Edu: Educational Web Data at Scale. <em>Hugging Face Datasets</em>. <a href="https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu">https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu</a></li>
  <li>Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. <em>EMNLP</em>. <a href="https://huggingface.co/docs/transformers">https://huggingface.co/docs/transformers</a></li>
  <li>Mangrulkar, S., Gugger, S., Debut, L., Belkada, Y., Paul, S., &amp; Bossan, B. (2022). PEFT &amp; TRL Documentation. <em>Hugging Face</em>. <a href="https://huggingface.co/docs">https://huggingface.co/docs</a></li>
  <li>Large-Traversaal. (2024). Urdu-Instruct Dataset (CC BY-SA 4.0). <em>Hugging Face Datasets</em>. <a href="https://huggingface.co/datasets/large-traversaal/urdu-instruct">https://huggingface.co/datasets/large-traversaal/urdu-instruct</a></li>
  <li>Yahma / Taori, R., Gulrajani, I., Zhang, T., et al. (2023). Alpaca-Cleaned Instruction Dataset. <em>Hugging Face Datasets</em>. <a href="https://huggingface.co/datasets/yahma/alpaca-cleaned">https://huggingface.co/datasets/yahma/alpaca-cleaned</a></li>
</ol>

</body>
</html>
"""


def build_latex_source(verified: dict) -> str:
    ci_i = verified["bootstrap_95ci"]["qalam_vs_instruct"]
    ci_b = verified["bootstrap_95ci"]["qalam_vs_base"]
    ci_d = verified["bootstrap_95ci"]["qalam_vs_direct_sft"]
    return rf"""\documentclass[11pt,letterpaper]{{article}}
\usepackage[margin=0.76in]{{geometry}}
\usepackage{{mathptmx}} % Times New Roman throughout
\usepackage{{titlesec}}
\usepackage{{booktabs}}
\usepackage{{array}}
\usepackage{{tabularx}}
\usepackage{{graphicx}}
\usepackage[table]{{xcolor}}
\usepackage[hidelinks]{{hyperref}}
\usepackage{{enumitem}}
\usepackage{{caption}}
\usepackage{{fancyhdr}}
\usepackage{{lastpage}}
\usepackage{{tikz}}
\usepackage{{eso-pic}}

\definecolor{{hdrgray}}{{HTML}}{{EEEEEE}}
\definecolor{{hlgray}}{{HTML}}{{F4F4F4}}
\definecolor{{bordergray}}{{HTML}}{{444444}}

% Exact heading sizes: 14 pt main headings, 12 pt subheadings, 11 pt body/captions/refs
\titleformat{{\section}}{{\fontsize{{14}}{{17}}\selectfont\bfseries}}{{\thesection.}}{{0.5em}}{{}}[\vspace{{1pt}}\titlerule]
\titleformat{{\subsection}}{{\fontsize{{12}}{{15}}\selectfont\bfseries}}{{\thesubsection}}{{0.5em}}{{}}
\titlespacing*{{\section}}{{0pt}}{{13pt}}{{6pt}}
\titlespacing*{{\subsection}}{{0pt}}{{10pt}}{{4pt}}

\captionsetup{{font={{normalsize,it}},labelfont={{normalsize,bf}}}}
\setlist[itemize]{{leftmargin=1.5em,itemsep=3pt,topsep=3pt}}

% Crisp black/grey border around every page
\AddToShipoutPictureBG{{%
  \begin{{tikzpicture}}[remember picture,overlay]
    \draw[color=bordergray,line width=0.95pt]
      ([xshift=0.42in,yshift=-0.36in]current page.north west)
      rectangle
      ([xshift=-0.42in,yshift=0.36in]current page.south east);
  \end{{tikzpicture}}%
}}

% Page numbers on pages 2+ ("Page X of Y")
\pagestyle{{fancy}}
\fancyhf{{}}
\renewcommand{{\headrulewidth}}{{0pt}}
\fancyfoot[C]{{\fontsize{{10}}{{12}}\selectfont\color{{bordergray}} Page \thepage\ of \pageref{{LastPage}}}}

\begin{{document}}

% ==================== PAGE 1: COVER & PROJECT INFO ====================
\thispagestyle{{empty}}
\begin{{center}}
  {{\fontsize{{10}}{{12}}\selectfont\textsc{{School of Electrical Engineering and Computer Science (SEECS), NUST}}}}\\[4pt]
  {{\fontsize{{17}}{{20}}\selectfont\textbf{{Large Language Models -- Group 01}}}}\\[4pt]
  {{\fontsize{{14.5}}{{18}}\selectfont\textbf{{Project Technical Report: Qalam-0.5B}}}}\\[5pt]
  {{\fontsize{{10.5}}{{13}}\selectfont Building a Bilingual (Urdu--English) Compact Language Model via Continual Pre-Training and Instruction Tuning}}\\[8pt]
  \rule{{\linewidth}}{{1.3pt}}\\[2pt]
  \rule{{\linewidth}}{{0.4pt}}\\[10pt]
\end{{center}}

\noindent
\fontsize{{9.5}}{{12}}\selectfont
\begin{{tabularx}}{{\linewidth}}{{|X|X|X|}}
\hline
\rowcolor{{hlgray}}
\textbf{{Course:}} Large Language Models & \textbf{{Instructor:}} Ma'am Naima Altaf & \textbf{{Date:}} 27 December 2026 \\
\hline
\rowcolor{{hlgray}}
\textbf{{Base Model:}} Qwen/Qwen2.5-0.5B (494M) & \textbf{{Department:}} SEECS, NUST & \textbf{{Group:}} Group 01 \\
\hline
\end{{tabularx}}

\vspace{{9pt}}
\noindent{{\fontsize{{12}}{{15}}\selectfont\textbf{{Team Members and Contributions}}}}\\[4pt]
\fontsize{{8.5}}{{11}}\selectfont
\begin{{tabularx}}{{\linewidth}}{{|c|l|c|X|}}
\hline
\rowcolor{{hdrgray}}
\textbf{{\#}} & \textbf{{Name}} & \textbf{{CMS ID}} & \textbf{{Contribution}} \\
\hline
1 & \textbf{{Furqan Ahmed Basra}} & 462974 & Project coordination, diagnosing and fixing the Stage 3 stop-token bug (\emph{{--train-chat-tokens}}), executing Stage 4 LLM-as-a-Judge evaluation, publishing models to Hugging Face, building the Gradio bilingual demo, and compiling the report. \\
\hline
2 & \textbf{{Adeel Hassan}} & 468032 & Auditing and cleaning the Urdu text corpus, streaming the FineWeb-Edu English replay buffer, constructing exact-token CPT mixes (Experiment 1 and 50M main mix), and running Stage 2 training. \\
\hline
3 & \textbf{{Abdullah Asim}} & 455340 & Analyzing the Stage 2 Urdu/English mixing-ratio trade-off (Q1), measuring held-out Urdu and English perplexity, filtering the bilingual ChatML SFT dataset, and verifying Stage 3 runs. \\
\hline
4 & \textbf{{Abdul Mueed Waheed}} & 465494 & Authoring and verifying the 60 bilingual Stage 4 prompts, running contamination checks, analyzing failure cases and bootstrap confidence intervals (Q2), and reviewing project documentation. \\
\hline
\end{{tabularx}}

\vspace{{10pt}}
\noindent{{\fontsize{{12}}{{15}}\selectfont\textbf{{All Project Links and Hosted Deliverables}}}}\\[4pt]
\begin{{tabularx}}{{\linewidth}}{{|l|l|X|}}
\hline
\rowcolor{{hdrgray}}
\textbf{{Category}} & \textbf{{Description}} & \textbf{{URL / Repository Path}} \\
\hline
\textbf{{GitHub Repo}} & Complete source code, notebooks, and demo & \url{{https://github.com/furqanahmadbasra/llm_project_sem7}} \\
\hline
\rowcolor{{hlgray}}
\textbf{{Main Model}} & Hugging Face: merged Qalam-0.5B (CPT + SFT) & \url{{https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft}} \\
\hline
\textbf{{CPT Model}} & Hugging Face: Stage 2 CPT (50M, 75/25) & \url{{https://huggingface.co/furqanahmadbasra/qalam-0.5b-cpt}} \\
\hline
\textbf{{Direct SFT}} & Hugging Face: Experiment 2 baseline (No CPT) & \url{{https://huggingface.co/furqanahmadbasra/qalam-0.5b-direct-sft}} \\
\hline
\textbf{{Live Demo}} & Gradio bilingual app (local CPU + Colab T4) & app/demo.py \& notebooks/05\_live\_demo\_colab.ipynb \\
\hline
\textbf{{Notebooks}} & Executed Colab runs (Stages 2, 3, and 4) & notebooks/02\_cpt\_training\_colab.ipynb, 03\_sft\_training\_colab.ipynb, 04\_evaluation\_colab.ipynb \\
\hline
\textbf{{Saved Results}} & Archived logs, judge CSVs, and figures & notebooks/runned\_stages\_all/ \& outputs/metrics/ \\
\hline
\end{{tabularx}}
\normalsize

\newpage

% ==================== PAGE 2+: MAIN REPORT ====================
\begin{{center}}
  {{\fontsize{{15.5}}{{19}}\selectfont\textbf{{Building a Bilingual (Urdu--English) Compact Language Model via Continual Pre-Training and Instruction Tuning}}}}
\end{{center}}

\subsection*{{Abstract}}
Compact language models with fewer than one billion parameters can run directly on a standard laptop, yet they typically perform poorly in Urdu. Even the official instruction-tuned \textbf{{Qwen2.5-0.5B-Instruct}} model often switches into English or Persian when prompted in Urdu. In this project, we adapted the raw base model \textbf{{Qwen/Qwen2.5-0.5B}} (494M parameters) into \textbf{{Qalam-0.5B}}, a bilingual Urdu--English assistant, through a two-stage pipeline: Continual Pre-Training (CPT) to build strong Urdu language modeling without losing English capability, followed by Supervised Fine-Tuning (SFT) to teach conversational instruction following in both languages.

Controlled 15M-token mixing experiments showed that a \textbf{{75\% Urdu / 25\% English}} ratio captured nearly all pure-Urdu perplexity gains with negligible English drift (+0.06\%). Scaling that mix to 50M tokens lowered held-out Urdu perplexity by \textbf{{65.0\%}} (12.602 to 4.412) while keeping English change to +1.85\%. During Stage 3, we identified and resolved a base-model ChatML stop-token defect by unfreezing just two embedding rows (1,792 weights), reducing stray turn-ending artifacts from 68\% to \textbf{{0\%}} and raising clean stops to 98.3\%. On a contamination-checked 60-prompt bilingual benchmark graded by \emph{{openai/gpt-oss-120b}}, Qalam-0.5B scored \textbf{{3.396 out of 5}}, outperforming official Qwen2.5-0.5B-Instruct (2.763; 39 wins to 9 losses; 95\% CI [+0.371, +0.904]) while preserving English quality (4.117 vs.\ 4.083). Compared with a Direct SFT baseline (3.529; statistically tied overall), Qalam-0.5B achieved 45.0\% lower Urdu perplexity and ranked first among all four models on Translation (3.075). All three merged models are publicly hosted on Hugging Face alongside an interactive Gradio demo.

\section{{Project Goal and Pipeline Overview}}
The central objective of this project was to convert a small, general-purpose base model (\emph{{Qwen/Qwen2.5-0.5B}}) into a dependable Urdu--English assistant while systematically investigating two core research questions:
\begin{{itemize}}
  \item \textbf{{Research Question 1 (Q1):}} During continual pre-training, does increasing the proportion of Urdu data improve Urdu fluency at the expense of English performance?
  \item \textbf{{Research Question 2 (Q2):}} Does continual pre-training followed by instruction tuning (\textbf{{CPT + SFT}}) yield a stronger bilingual assistant than applying instruction tuning directly to the base model (\textbf{{Direct SFT}})?
\end{{itemize}}
To answer both questions rigorously, we structured the project into four connected stages: Stage 1 data curation and exact-token mixing, Stage 2 CPT ablations and 50M-token scaling, Stage 3 SFT and stop-token repair, and Stage 4 bilingual evaluation, failure analysis, and deployment.

\section{{Stage 1: Data Curation and Preparation}}
We started from our Assignment 1 Urdu splits (1,912 MB of training data) and audited them using Qwen2.5's native 151,665-token vocabulary. Because Urdu averages \textbf{{3.12 Qwen2.5 tokens per word}} compared with roughly 1.32 in English, every language mix was built by \emph{{exact token count}}. Our normalization script (\emph{{src/preprocess/normalize.py}}) stripped residual HTML tags, control characters, fragments under 150 characters, and Wikipedia city stubs while preserving ZWNJ characters needed for Nastaliq shaping.

To prevent English forgetting, we streamed educational English text from \emph{{HuggingFaceFW/fineweb-edu}} into a 25M-token replay pool and a separate 500K-token validation split. Using seed 42, we constructed three matched 15M-token mixes (100/0, 75/25, 50/50) and one 50M-token main mix (75/25). For Stage 3 SFT, we combined 15,000 filtered Urdu conversations from \emph{{large-traversaal/urdu-instruct}} with 15,000 English pairs from \emph{{yahma/alpaca-cleaned}}, formatted them in ChatML, and split them 95/5 (28,500 train / 1,500 val). Table 1 and Figure 1 summarize these datasets.

\begin{{table}}[h]
\centering
\caption{{Summary of curated Stage 1 datasets for CPT ablations, Main CPT, and bilingual SFT (seed = 42).}}
\footnotesize
\begin{{tabular}}{{@{{}}llccc@{{}}}}
\toprule
\rowcolor{{hdrgray}} \textbf{{Dataset File}} & \textbf{{Purpose}} & \textbf{{Docs / Rows}} & \textbf{{Exact Tokens}} & \textbf{{UR / EN Share}} \\
\midrule
val\_ur.jsonl / test\_ur.jsonl & Held-out Urdu Val \& Test PPL & 558 / 514 docs & 503,264 / 500,352 & 100\% / 0\% \\
val\_en.jsonl & Held-out English Val PPL & 591 docs & 500,143 & 0\% / 100\% \\
exp1\_ur100\_en0\_15m & Exp 1A (Pure Urdu, no replay) & 16,066 UR / 0 EN & 15,004,083 & 100.0\% / 0.0\% \\
exp1\_ur75\_en25\_15m & Exp 1B (75/25 replay test) & 12,080 UR / 4,039 EN & 15,000,470 & 75.0\% / 25.0\% \\
exp1\_ur50\_en50\_15m & Exp 1C (50/50 replay test) & 7,974 UR / 8,406 EN & 15,000,875 & 50.0\% / 50.0\% \\
\rowcolor{{hlgray}} \textbf{{cpt\_main\_ur75\_en25\_50m}} & \textbf{{Main CPT training corpus}} & \textbf{{39,717 UR / 14,055 EN}} & \textbf{{50,006,494}} & \textbf{{75.0\% / 25.0\%}} \\
sft\_train / sft\_val & Bilingual ChatML SFT & 28,500 / 1,500 rows & 5.05M / 264K & 50.0\% / 50.0\% \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[h]
\centering
\includegraphics[width=0.95\linewidth]{{figures_color/fig1_stage1_data.png}}
\caption{{Stage 1 data composition: exact Qwen2.5 token budgets across the four CPT mixes (left) and task distribution across the 15,000 filtered Urdu SFT conversations (right).}}
\end{{figure}}

\section{{Stage 2: Continual Pre-Training (CPT) and Research Question 1}}
Stage 2 adapted base \emph{{Qwen/Qwen2.5-0.5B}} on packed 1,024-token sequences using LoRA ($r=32, \alpha=64$, dropout 0.05) across all seven linear projections (17.60M trainable parameters, 3.44\% of the model), effective batch size 32, peak learning rate $2\times 10^{{-4}}$, cosine decay with 5\% warmup, weight decay 0.01, and seed 42. All three Q1 mixes ran for 458 steps (15M tokens); Main CPT scaled the winning 75/25 mix to 1,526 steps (50M tokens, 151.2 minutes on Colab L4). Figure 2 compares the Colab loss curves for 100/0 and 75/25.

\begin{{figure}}[h]
\centering
\includegraphics[width=0.95\linewidth]{{figures_color/fig2_cpt_loss_panels.png}}
\caption{{Actual Stage 2 training and validation loss curves recorded in Colab: Exp 1A (100/0, left) shows rising English validation loss, whereas Main CPT (75/25, 50M tokens, right) keeps English validation loss flat.}}
\end{{figure}}

\subsection{{Answer to Q1: Does More Urdu Data Hurt English?}}
\textbf{{Yes, when English replay is removed entirely.}} As reported in Table 2 and Figure 3, held-out Urdu validation perplexity fell monotonically across 50/50 (5.934), 75/25 (5.591), and 100/0 (5.347), while dropping English replay at 100/0 increased English perplexity by \textbf{{+8.73\%}} (13.453 to 14.627). The 75/25 mix preserved English (+0.06\% at 15M) and scaled to 50M tokens at \textbf{{4.412 Urdu Val PPL ($-65.0\%$)}} and \textbf{{4.482 Urdu Test PPL ($-63.3\%$)}} with only +1.85\% English drift.

\begin{{table}}[h]
\centering
\caption{{Stage 2 held-out perplexity across Base, Instruct, matched 15M-token mixes, and the 50M-token Main CPT model (lower is better).}}
\footnotesize
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
\rowcolor{{hdrgray}} \textbf{{Model / Run}} & \textbf{{Tokens}} & \textbf{{Steps}} & \textbf{{UR Val PPL}} & \textbf{{UR Test PPL}} & \textbf{{EN Val PPL}} & \textbf{{$\Delta$UR / $\Delta$EN}} \\
\midrule
Qwen2.5-0.5B (Base) & 0 & -- & 12.602 & 12.202 & 13.453 & 0.0\% / 0.0\% \\
Qwen2.5-0.5B-Instruct & 0 & -- & 13.655 & 13.191 & 14.513 & +8.4\% / +7.9\% \\
Exp 1C (50/50) & 15M & 458 & 5.934 & 5.964 & 13.342 & $-52.9\%$ / $-0.8\%$ \\
Exp 1B (75/25) & 15M & 458 & 5.591 & 5.630 & 13.461 & $-55.6\%$ / +0.1\% \\
Exp 1A (100/0) & 15M & 458 & 5.347 & 5.382 & 14.627 & $-57.6\%$ / +8.7\% \\
\rowcolor{{hlgray}} \textbf{{Main CPT (75/25)}} & \textbf{{50M}} & \textbf{{1,526}} & \textbf{{4.412}} & \textbf{{4.482}} & \textbf{{13.702}} & \textbf{{$-65.0\%$ / +1.9\%}} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[h]
\centering
\includegraphics[width=0.95\linewidth]{{figures_color/fig3_cpt_ppl_tradeoff.png}}
\caption{{Held-out Urdu and English validation perplexity (left) and relative percentage change from Base (right).}}
\end{{figure}}

\section{{Stage 3: Supervised Fine-Tuning (SFT) and the Stop-Token Fix}}
Stage 3 trained Qalam-0.5B (CPT+SFT) and Direct SFT on identical 28,500 ChatML conversations (2 epochs, 1,782 steps, batch 32, max length 1,024, lr $2\times 10^{{-4}}$, LoRA $r=32, \alpha=64$, seed 42). In v1, 2,256 untrained base embedding rows matched \emph{{<|im\_end|>}} (cosine $>0.9999$), causing 68--72\% stray turn-ending artifacts. Passing \emph{{trainable\_token\_indices=[151644, 151645]}} (1,792 weights) and subclassing \emph{{SafeSFTTrainer}} reduced near-duplicates from 2,256 to 1, cut SFT Urdu validation loss from 0.8904 to 0.6084 (Figure 4), and eliminated 100\% of stray artifacts (Table 3, Figure 5).

\begin{{table}}[h]
\centering
\caption{{Qalam-0.5B generation health and judge performance before vs.\ after fixing the <|im\_end|> stop token.}}
\footnotesize
\begin{{tabular}}{{@{{}}lccl@{{}}}}
\toprule
\rowcolor{{hdrgray}} \textbf{{Metric (Qalam-0.5B CPT + SFT)}} & \textbf{{Before Fix v1 (n=300)}} & \textbf{{After Fix v2 (n=60)}} & \textbf{{Outcome}} \\
\midrule
<|im\_end|> twin rows in embedding table & 2,256 & 1 & Resolved at weight level \\
SFT Urdu / English validation loss & 0.8904 / 1.3414 & 0.6084 / 1.1233 & $-0.282$ / $-0.218$ lower \\
Clean stops / Token-limit cutoffs & 0.0\% / 56.7\% & 98.3\% / 1.7\% & +98.3\% clean stops \\
Stray artifacts & 36.7\% (110/300) & 0.0\% (0/60) & 100\% eliminated \\
\rowcolor{{hlgray}} \textbf{{Overall Judge Score (vs.\ Instruct)}} & \textbf{{2.514 ($-0.209$)}} & \textbf{{3.396 (+0.633)}} & \textbf{{Flipped Loss $\to$ Win}} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[h]
\centering
\includegraphics[width=0.95\linewidth]{{figures_color/fig4_sft_loss_panels.png}}
\caption{{Actual Stage 3 v2 SFT loss curves: Qalam-0.5B (left, 0.6084 Urdu loss) vs.\ Direct SFT (right, 0.6784).}}
\end{{figure}}

\begin{{figure}}[h]
\centering
\includegraphics[width=0.95\linewidth]{{figures_color/fig5_bugfix_impact.png}}
\caption{{Quantitative effect of --train-chat-tokens on turn-ending failure rates (left) and Stage 4 overall scores (right).}}
\end{{figure}}

\section{{Stage 4: Evaluation Results and Research Question 2}}
All four models were evaluated on 60 contamination-checked prompts (20 QA, 20 Summarization, 20 Translation; 30 Urdu, 30 English; greedy decoding, max 512 tokens) graded by \emph{{openai/gpt-oss-120b}} (Tables 4--6, Figures 6--7). Qalam-0.5B beat official Instruct significantly ({ci_i['mean_diff']:+.3f}, 95\% CI [{ci_i['ci95_low']:+.3f}, {ci_i['ci95_high']:+.3f}], {ci_i['wins']}--{ci_i['losses']}) and Base ({ci_b['mean_diff']:+.3f}), nearly doubling Instruct in Urdu (2.675 vs.\ 1.442) with zero English forgetting (4.117 vs.\ 4.083). Against Direct SFT (3.529 vs.\ 3.396; 95\% CI [{ci_d['ci95_low']:+.3f}, {ci_d['ci95_high']:+.3f}]), overall judge scores are statistically tied, while CPT+SFT keeps 45.0\% lower post-SFT Urdu perplexity (5.496 vs.\ 9.999) and ranks first on Translation (3.075).

\begin{{table}}[h]
\centering
\caption{{Stage 4 master LLM-as-a-Judge results (final\_dev\_60, $n=60$, 1--5 scale).}}
\footnotesize
\begin{{tabular}}{{@{{}}lccccccc@{{}}}}
\toprule
\rowcolor{{hdrgray}} \textbf{{Model}} & \textbf{{Fluency}} & \textbf{{Accuracy}} & \textbf{{Instruct}} & \textbf{{Lang.}} & \textbf{{Urdu}} & \textbf{{English}} & \textbf{{Overall}} \\
\midrule
Qwen2.5-0.5B (Base) & 1.933 & 1.483 & 1.317 & 2.550 & 1.333 & 2.308 & 1.821 \\
Qwen2.5-0.5B-Instruct & 3.050 & 1.950 & 2.283 & 3.767 & 1.442 & 4.083 & 2.763 \\
Direct SFT (No CPT, Exp 2) & 4.250 & 2.500 & 2.517 & 4.850 & 2.908 & 4.150 & 3.529 \\
\rowcolor{{hlgray}} \textbf{{Qalam-0.5B (CPT + SFT)}} & \textbf{{4.083}} & \textbf{{2.300}} & \textbf{{2.483}} & \textbf{{4.717}} & \textbf{{2.675}} & \textbf{{4.117}} & \textbf{{3.396}} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[h]
\centering
\caption{{Mean judge score (1--5) by task category and target output language (10 prompts per cell).}}
\footnotesize
\begin{{tabular}}{{@{{}}lccccccc@{{}}}}
\toprule
\rowcolor{{hdrgray}} \textbf{{Model}} & \textbf{{QA (EN)}} & \textbf{{QA (UR)}} & \textbf{{Summ. (EN)}} & \textbf{{Summ. (UR)}} & \textbf{{UR$\to$EN}} & \textbf{{EN$\to$UR}} & \textbf{{Overall}} \\
\midrule
Base & 3.700 & 1.325 & 2.225 & 1.475 & 1.000 & 1.200 & 1.821 \\
Instruct & 4.575 & 1.800 & 4.725 & 1.150 & 2.950 & 1.375 & 2.763 \\
Direct SFT & 4.450 & 2.650 & 4.675 & 3.550 & 3.325 & 2.525 & 3.529 \\
\rowcolor{{hlgray}} \textbf{{Qalam-0.5B (CPT + SFT)}} & \textbf{{4.225}} & \textbf{{2.525}} & \textbf{{4.625}} & \textbf{{2.850}} & \textbf{{3.500}} & \textbf{{2.650}} & \textbf{{3.396}} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[h]
\centering
\caption{{Paired head-to-head statistical tests (10,000-resample 95\% bootstrap CIs, $n=60$).}}
\footnotesize
\begin{{tabular}}{{@{{}}lcccl@{{}}}}
\toprule
\rowcolor{{hdrgray}} \textbf{{Comparison (A vs.\ B)}} & \textbf{{Mean Diff}} & \textbf{{95\% Bootstrap CI}} & \textbf{{Win / Tie / Loss}} & \textbf{{Statistical Verdict}} \\
\midrule
Qalam-0.5B vs.\ Base & {ci_b['mean_diff']:+.3f} & [{ci_b['ci95_low']:+.3f}, {ci_b['ci95_high']:+.3f}] & {ci_b['wins']} / {ci_b['ties']} / {ci_b['losses']} & Significant win \\
\rowcolor{{hlgray}} \textbf{{Qalam-0.5B vs.\ Instruct}} & \textbf{{{ci_i['mean_diff']:+.3f}}} & \textbf{{[{ci_i['ci95_low']:+.3f}, {ci_i['ci95_high']:+.3f}]}} & \textbf{{{ci_i['wins']} / {ci_i['ties']} / {ci_i['losses']}}} & \textbf{{Significant win}} \\
Qalam-0.5B vs.\ Direct SFT & {ci_d['mean_diff']:+.3f} & [{ci_d['ci95_low']:+.3f}, {ci_d['ci95_high']:+.3f}] & {ci_d['wins']} / {ci_d['ties']} / {ci_d['losses']} & Statistically tied \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[h]
\centering
\includegraphics[width=0.95\linewidth]{{figures_color/fig6_stage4_rubric_lang.png}}
\caption{{Stage 4 scores by rubric dimension (left) and by output language (right).}}
\end{{figure}}

\begin{{figure}}[h]
\centering
\includegraphics[width=0.88\linewidth]{{figures_color/fig7_stage4_tasks.png}}
\caption{{Stage 4 mean judge scores by task category (QA, Summarization, Translation).}}
\end{{figure}}

\section{{Failure-Case Analysis, Limitations, Hosting, and Conclusion}}
Qalam-0.5B maintained proper Urdu script on 30/30 Urdu prompts (vs.\ 10/30 code-switching failures on official Instruct), preserved English performance (4.117), and led bilingual Translation (3.075), while showing honest 0.5B limitations on Urdu factual QA, EN$\to$UR meaning drift (due to missing parallel pairs in \emph{{urdu-instruct}}), and occasional \emph{{Reasoning:}} header leakage. All three merged checkpoints (\emph{{qalam-0.5b-sft}}, \emph{{qalam-0.5b-cpt}}, \emph{{qalam-0.5b-direct-sft}}) are publicly hosted on Hugging Face, paired with an offline-capable four-tab Gradio app (\emph{{app/demo.py}}) and free Colab T4 launcher (\emph{{notebooks/05\_live\_demo\_colab.ipynb}}).

\section{{References}}
\normalsize
\begin{{enumerate}}[leftmargin=1.8em,itemsep=4pt]
  \item Qwen Team. (2024). \emph{{Qwen2.5 Technical Report}}. Alibaba Cloud. \url{{https://qwenlm.github.io/blog/qwen2.5/}}
  \item Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., \& Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. \emph{{ICLR 2022}}. \url{{https://arxiv.org/abs/2106.09685}}
  \item Penedo, G., Kydl\'i\v{{c}}ek, H., Lozhkov, A., Mitchell, M., Raffel, C., von Werra, L., \& Wolf, T. (2024). FineWeb-Edu: Educational Web Data at Scale. \emph{{Hugging Face Datasets}}. \url{{https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu}}
  \item Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. \emph{{EMNLP}}. \url{{https://huggingface.co/docs/transformers}}
  \item Mangrulkar, S., Gugger, S., Debut, L., Belkada, Y., Paul, S., \& Bossan, B. (2022). PEFT \& TRL Documentation. \emph{{Hugging Face}}. \url{{https://huggingface.co/docs}}
  \item Large-Traversaal. (2024). Urdu-Instruct Dataset (CC BY-SA 4.0). \emph{{Hugging Face Datasets}}. \url{{https://huggingface.co/datasets/large-traversaal/urdu-instruct}}
  \item Yahma / Taori, R., Gulrajani, I., Zhang, T., et al. (2023). Alpaca-Cleaned Instruction Dataset. \emph{{Hugging Face Datasets}}. \url{{https://huggingface.co/datasets/yahma/alpaca-cleaned}}
\end{{enumerate}}

\end{{document}}
"""


def find_browser() -> Path:
    for cand in CHROME_CANDIDATES:
        if cand.is_file():
            return cand
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found for headless PDF printing.")


def compile_pdf(html_path: Path, pdf_path: Path) -> None:
    browser = find_browser()
    file_url = html_path.resolve().as_uri()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not pdf_path.is_file():
        raise RuntimeError(f"PDF compilation failed (rc={res.returncode}): {res.stderr}")


def stamp_page_borders(pdf_path: Path) -> None:
    """Stamp a crisp vector black/grey border onto every page of the compiled PDF."""
    border_pdf = COLLECTED_DIR / "_page_border_overlay.pdf"
    fig = plt.figure(figsize=(8.5, 11.0))
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 8.5)
    ax.set_ylim(0, 11.0)
    ax.axis("off")
    ax.patch.set_alpha(0.0)
    rect = plt.Rectangle(
        (0.42, 0.36),
        8.5 - 0.84,
        11.0 - 0.72,
        fill=False,
        edgecolor="#444444",
        linewidth=0.95,
    )
    ax.add_patch(rect)
    fig.savefig(border_pdf, format="pdf", transparent=True)
    plt.close(fig)

    border_reader = PdfReader(str(border_pdf))
    border_page = border_reader.pages[0]

    writer = PdfWriter(clone_from=str(pdf_path))
    for page in writer.pages:
        page.merge_page(border_page)

    with open(pdf_path, "wb") as f:
        writer.write(f)


def main() -> None:
    verified = json.loads((COLLECTED_DIR / "verified_metrics.json").read_text(encoding="utf-8"))
    figs = build_colored_figures()
    html = build_html(figs, verified)
    COLLECTED_DIR.mkdir(parents=True, exist_ok=True)
    HTML_OUT.write_text(html, encoding="utf-8")
    TEX_OUT.write_text(build_latex_source(verified), encoding="utf-8")
    compile_pdf(HTML_OUT, PDF_OUT)
    stamp_page_borders(PDF_OUT)

    reader = PdfReader(str(PDF_OUT))
    print(f"[OK] Generated PDF: {PDF_OUT}")
    print(f"[OK] Generated TeX: {TEX_OUT}")
    print(f"[INFO] PDF Pages: {len(reader.pages)} | Size: {PDF_OUT.stat().st_size / 1024:.1f} KB")
    for idx, page in enumerate(reader.pages, 1):
        txt = (page.extract_text() or "").strip().splitlines()
        first_line = txt[0][:90] if txt else "(empty)"
        print(f"  Page {idx}: {len(txt)} lines | starts with: {first_line}")


if __name__ == "__main__":
    main()
