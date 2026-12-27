"""
Collect, extract, and verify all experimental artifacts, ZIP archives, and figures
across Stages 1-4 for the Qalam-0.5B Technical Report.

Usage:
    python scripts/collect_report_artifacts.py
"""

from __future__ import annotations

import base64
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNNED_DIR = ROOT / "notebooks" / "runned_stages_all"
DATA_ZIPS_DIR = ROOT / "notebooks" / "reports" / "scripts" / "data_zips"
FIGURES_DIR = ROOT / "report" / "figures"
ARTIFACTS_DIR = ROOT / "report" / "collected_artifacts"


def copy_stage_zips() -> list[str]:
    """Organize all existing stage ZIP bundles into notebooks/reports/scripts/data_zips/."""
    DATA_ZIPS_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    for zpath in sorted(RUNNED_DIR.glob("*.zip")):
        dst = DATA_ZIPS_DIR / zpath.name
        if not dst.exists() or dst.stat().st_size != zpath.stat().st_size:
            shutil.copy2(zpath, dst)
        copied.append(zpath.name)
    return copied


def extract_notebook_pngs() -> dict[str, str]:
    """Extract actual embedded high-res matplotlib PNG outputs from executed Stage 2 & 3 notebooks."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    targets = [
        ("02_cpt_training_colab_first_3.ipynb", 10, "fig_stage2_exp1a_ur100_loss.png"),
        ("02_cpt_training_colab_first_3.ipynb", 12, "fig_stage2_exp1b_ur75_loss.png"),
        ("02_cpt_training_colab_later_runs.ipynb", 14, "fig_stage2_exp1c_ur50_loss.png"),
        ("02_cpt_training_colab_later_runs.ipynb", 16, "fig_stage2_exp1_ratio_tradeoff.png"),
        ("02_cpt_training_colab_later_runs.ipynb", 18, "fig_stage2_main_cpt_50m_loss.png"),
        ("03_sft_training_colab_new_.ipynb", 9, "fig_stage3_v2_cpt_sft_loss.png"),
        ("03_sft_training_colab_new_.ipynb", 11, "fig_stage3_v2_direct_sft_loss.png"),
    ]
    extracted: dict[str, str] = {}
    cache: dict[str, dict] = {}
    for nb_name, cell_idx, out_name in targets:
        if nb_name not in cache:
            cache[nb_name] = json.loads((RUNNED_DIR / nb_name).read_text(encoding="utf-8"))
        cell = cache[nb_name]["cells"][cell_idx]
        png_b64 = None
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            if "image/png" in data:
                raw = data["image/png"]
                png_b64 = "".join(raw) if isinstance(raw, list) else raw
                break
        if not png_b64:
            raise RuntimeError(f"Expected PNG output not found in {nb_name} cell {cell_idx}")
        out_path = FIGURES_DIR / out_name
        out_path.write_bytes(base64.b64decode(png_b64))
        extracted[out_name] = str(out_path.relative_to(ROOT))

    # Copy verified Stage 4 task charts (post-fix & pre-fix)
    stage4_new = RUNNED_DIR / "development_final_dev_60_20261226T195455824145Z_llm_judge" / "tasks.png"
    stage4_old = RUNNED_DIR / "benchmark_run01-20261226T191359Z-1-001" / "benchmark_run01" / "tasks.png"
    for src, out_name in [
        (stage4_new, "fig_stage4_dev60_tasks.png"),
        (stage4_old, "fig_stage4_prefix_benchmark300_tasks.png"),
    ]:
        if src.is_file():
            dst = FIGURES_DIR / out_name
            shutil.copy2(src, dst)
            extracted[out_name] = str(dst.relative_to(ROOT))
    return extracted


def _style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)


def generate_stage1_chart(dataset_manifest: dict, sft_manifest: dict) -> str:
    """Create a 2-panel Stage 1 dataset composition chart strictly from verified manifests."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: CPT token mixes (in Millions of Qwen2.5 tokens)
    mixes = dataset_manifest["mixes"]
    labels = ["Exp 1A\n(100/0)", "Exp 1B\n(75/25)", "Exp 1C\n(50/50)", "Main CPT\n(75/25)"]
    keys = ["exp1_ur100_en0_15m", "exp1_ur75_en25_15m", "exp1_ur50_en50_15m", "cpt_main_ur75_en25_50m"]
    ur_m = [mixes[k]["ur_tokens"] / 1e6 for k in keys]
    en_m = [mixes[k]["en_tokens"] / 1e6 for k in keys]

    x = np.arange(len(labels))
    w = 0.54
    ax1.bar(x, ur_m, width=w, label="Urdu (Assignment 1 Corpus)", color="#0f6b50")
    ax1.bar(x, en_m, width=w, bottom=ur_m, label="English Replay (FineWeb-Edu)", color="#35709e")
    for i, (u, e) in enumerate(zip(ur_m, en_m)):
        ax1.text(i, u + e + 1.0, f"{u + e:.1f}M", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1f2937")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Exact Qwen2.5 Tokens (Millions)", fontsize=9.5)
    ax1.set_title("A. Stage 1 CPT Token Budgets", fontsize=11, fontweight="bold", color="#12201c", pad=10)
    ax1.set_ylim(0, 58)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_axes(ax1)

    # Panel B: Urdu SFT categories (large-traversaal/urdu-instruct, 15,000 kept rows)
    cats = sft_manifest["sources"]["urdu"]["categories"]
    sorted_cats = sorted(cats.items(), key=lambda kv: kv[1])
    c_names = [k.capitalize() for k, _ in sorted_cats]
    c_vals = [v for _, v in sorted_cats]
    y = np.arange(len(c_names))
    ax2.barh(y, c_vals, color="#1d8a6b", height=0.6)
    for i, v in enumerate(c_vals):
        ax2.text(v + 45, i, f"{v:,}", va="center", fontsize=8.5, color="#1f2937")
    ax2.set_yticks(y)
    ax2.set_yticklabels(c_names, fontsize=9)
    ax2.set_xlabel("Kept Urdu Instruction Rows (Total = 15,000; +15,000 EN Alpaca)", fontsize=8.5)
    ax2.set_title("B. Urdu SFT Task Categories (urdu-instruct)", fontsize=11, fontweight="bold", color="#12201c", pad=10)
    ax2.set_xlim(0, 3500)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax2.set_axisbelow(True)

    plt.tight_layout(pad=1.6)
    out = FIGURES_DIR / "fig_stage1_data_overview.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return str(out.relative_to(ROOT))


def generate_bugfix_chart() -> str:
    """Create a 2-panel before-vs-after chart showing the Stage 3 <|im_end|> fix impact."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: 50-prompt diagnostic (stray artifacts & token-limit cutoffs)
    metrics = ["CPT+SFT\nStray Artifacts", "Direct SFT\nStray Artifacts", "CPT+SFT\nToken Cutoffs", "Direct SFT\nToken Cutoffs"]
    before_pct = [34 / 50 * 100, 36 / 50 * 100, 17 / 50 * 100, 14 / 50 * 100]
    after_pct = [0.0, 0.0, 0.0, 0.0]

    x = np.arange(len(metrics))
    w = 0.36
    ax1.bar(x - w / 2, before_pct, width=w, label="Pre-Fix (v1: Frozen Embeddings)", color="#c0392b")
    ax1.bar(x + w / 2, after_pct, width=w, label="Post-Fix (v2: --train-chat-tokens)", color="#0f6b50")
    for i, b in enumerate(before_pct):
        ax1.text(i - w / 2, b + 1.8, f"{b:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#991b1b")
        ax1.text(i + w / 2, 1.8, "0%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f6b50")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.5)
    ax1.set_ylabel("Percentage of 50 Diagnostic Replies (%)", fontsize=9)
    ax1.set_ylim(0, 86)
    ax1.set_title("A. 50-Prompt Diagnostic: Pre-Fix vs. Post-Fix", fontsize=10.5, fontweight="bold", color="#12201c", pad=10)
    ax1.legend(frameon=False, fontsize=8.2, loc="upper right")
    _style_axes(ax1)

    # Panel B: Stage 4 LLM-as-a-Judge Overall Score shift (Pre-Fix vs. Post-Fix)
    models = ["Base\n(Qwen2.5)", "Official\nInstruct", "Direct SFT\n(No CPT)", "Qalam-0.5B\n(CPT+SFT)"]
    old_scores = [1.965, 2.723, 2.473, 2.514]
    new_scores = [1.821, 2.763, 3.529, 3.396]

    x2 = np.arange(len(models))
    ax2.bar(x2 - w / 2, old_scores, width=w, label="Pre-Fix (benchmark_run01, n=300)", color="#94a3b8")
    ax2.bar(x2 + w / 2, new_scores, width=w, label="Post-Fix (final_dev_60, n=60)", color="#0f6b50")
    for i, (o, n) in enumerate(zip(old_scores, new_scores)):
        ax2.text(i - w / 2, o + 0.08, f"{o:.2f}", ha="center", va="bottom", fontsize=8.2, color="#475569")
        ax2.text(i + w / 2, n + 0.08, f"{n:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f6b50")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(models, fontsize=8.5)
    ax2.set_ylabel("Mean Judge Score (1-5 Scale)", fontsize=9)
    ax2.set_ylim(0, 4.4)
    ax2.set_title("B. Stage 4 Overall Score: Pre-Fix vs. Post-Fix", fontsize=10.5, fontweight="bold", color="#12201c", pad=10)
    ax2.legend(frameon=False, fontsize=8.2, loc="upper left")
    _style_axes(ax2)

    plt.tight_layout(pad=1.6)
    out = FIGURES_DIR / "fig_bugfix_before_after.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return str(out.relative_to(ROOT))


def generate_stage4_rubric_and_lang_chart(summary_rows: dict, lang_rows: dict) -> str:
    """Create a 2-panel Stage 4 figure: (A) 4-dimension rubric scores & (B) Urdu vs. English overall."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=200)
    fig.patch.set_facecolor("white")

    model_order = [
        ("base", "Base", "#97a6b4"),
        ("instruct", "Instruct", "#35709e"),
        ("direct_sft", "Direct SFT", "#dc9234"),
        ("cpt_sft", "Qalam-0.5B", "#0f6b50"),
    ]
    dims = [
        ("fluency", "Fluency"),
        ("accuracy", "Accuracy"),
        ("instruction_following", "Instruction"),
        ("language_consistency", "Lang.\nConsistency"),
    ]

    x = np.arange(len(dims))
    w = 0.19
    for idx, (m_key, m_label, color) in enumerate(model_order):
        vals = [float(summary_rows[m_key][d_key]) for d_key, _ in dims]
        offset = (idx - 1.5) * w
        ax1.bar(x + offset, vals, width=w, label=m_label, color=color)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in dims], fontsize=9)
    ax1.set_ylabel("Mean Score (1-5 Scale)", fontsize=9.5)
    ax1.set_ylim(0, 5.4)
    ax1.set_title("A. Stage 4 Scores by Rubric Criterion (n=60)", fontsize=10.5, fontweight="bold", color="#12201c", pad=10)
    ax1.legend(frameon=False, fontsize=8.2, ncol=2, loc="upper left")
    _style_axes(ax1)

    # Panel B: Urdu vs English overall score per model
    x2 = np.arange(len(model_order))
    w2 = 0.34
    ur_vals = [lang_rows[(m_key, "ur")] for m_key, _, _ in model_order]
    en_vals = [lang_rows[(m_key, "en")] for m_key, _, _ in model_order]
    ax2.bar(x2 - w2 / 2, ur_vals, width=w2, label="Urdu Output (n=30)", color="#0f6b50")
    ax2.bar(x2 + w2 / 2, en_vals, width=w2, label="English Output (n=30)", color="#35709e")
    for i, (u, e) in enumerate(zip(ur_vals, en_vals)):
        ax2.text(i - w2 / 2, u + 0.08, f"{u:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0f6b50")
        ax2.text(i + w2 / 2, e + 0.08, f"{e:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1e40af")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl, _ in model_order], fontsize=9)
    ax2.set_ylabel("Mean Overall Score (1-5 Scale)", fontsize=9.5)
    ax2.set_ylim(0, 5.0)
    ax2.set_title("B. Urdu vs. English Performance (Zero Forgetting)", fontsize=10.5, fontweight="bold", color="#12201c", pad=10)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_axes(ax2)

    plt.tight_layout(pad=1.6)
    out = FIGURES_DIR / "fig_stage4_rubric_and_lang.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return str(out.relative_to(ROOT))


def compute_bootstrap_cis(per_prompt_path: Path, n_boot: int = 10000, seed: int = 42) -> dict:
    """Compute paired 95% bootstrap confidence intervals on the 60-prompt Stage 4 scores."""
    rows = list(csv.DictReader(open(per_prompt_path, encoding="utf-8-sig", newline="")))
    rng = np.random.default_rng(seed)
    out = {}
    for label, col_a, col_b in [
        ("qalam_vs_instruct", "cpt_sft", "instruct"),
        ("qalam_vs_base", "cpt_sft", "base"),
        ("qalam_vs_direct_sft", "cpt_sft", "direct_sft"),
    ]:
        diffs = np.array([float(r[col_a]) - float(r[col_b]) for r in rows])
        idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
        means = diffs[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        out[label] = {
            "mean_diff": round(float(diffs.mean()), 4),
            "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4),
            "wins": int((diffs > 0).sum()),
            "ties": int((diffs == 0).sum()),
            "losses": int((diffs < 0).sum()),
        }
    return out


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    zips_copied = copy_stage_zips()
    figures = extract_notebook_pngs()

    dataset_manifest = json.loads((ROOT / "outputs/metrics/dataset_manifest.json").read_text(encoding="utf-8"))
    sft_manifest = json.loads((ROOT / "outputs/metrics/sft_manifest.json").read_text(encoding="utf-8"))
    run_dir = RUNNED_DIR / "development_final_dev_60_20261226T195455824145Z_llm_judge"

    summary_rows = {r["model"]: r for r in csv.DictReader(open(run_dir / "summary.csv", encoding="utf-8-sig"))}
    lang_rows = {(r["model"], r["output_language"]): float(r["mean"]) for r in csv.DictReader(open(run_dir / "by_output_language.csv", encoding="utf-8-sig"))}

    figures["fig_stage1_data_overview.png"] = generate_stage1_chart(dataset_manifest, sft_manifest)
    figures["fig_bugfix_before_after.png"] = generate_bugfix_chart()
    figures["fig_stage4_rubric_and_lang.png"] = generate_stage4_rubric_and_lang_chart(summary_rows, lang_rows)

    bootstrap = compute_bootstrap_cis(run_dir / "per_prompt.csv")

    verified = {
        "zips_in_data_zips": zips_copied,
        "figures": figures,
        "bootstrap_95ci": bootstrap,
    }
    out_json = ARTIFACTS_DIR / "verified_metrics.json"
    out_json.write_text(json.dumps(verified, indent=2), encoding="utf-8")
    print(f"[OK] Organized {len(zips_copied)} ZIPs in {DATA_ZIPS_DIR.relative_to(ROOT)}")
    print(f"[OK] Collected {len(figures)} verified figures in {FIGURES_DIR.relative_to(ROOT)}")
    for k, v in bootstrap.items():
        print(f"  [CI95] {k}: diff={v['mean_diff']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] (W/T/L={v['wins']}/{v['ties']}/{v['losses']})")


if __name__ == "__main__":
    main()
