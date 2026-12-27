# Qalam-0.5B: Bilingual (Urdu–English) Compact Language Model

**Large Language Models — Group 01 | SEECS, NUST**
**Members:** Furqan Ahmed Basra (462974) · Adeel Hassan (468032) · Abdullah Asim (455340) · Abdul Mueed Waheed (465494)
**Instructor:** Ma'am Naima Altaf

Adapting **`Qwen/Qwen2.5-0.5B`** (494M parameters, Byte-Level BPE tokenizer with 151,665 active tokens) into a compact bilingual **Urdu–English** assistant via a controlled four-stage pipeline:

| Stage | Summary & Key Verified Outcome | Documentation |
| :--- | :--- | :--- |
| **Stage 1 — Data Curation** | Cleaned A1 Urdu corpus + `FineWeb-Edu` English replay, mixed by **exact Qwen2.5 token counts** (`15M` Exp 1 mixes + `50M` 75/25 Main CPT) + `28,500`/`1,500` ChatML SFT splits. | **[STAGE1.md](STAGE1.md)** |
| **Stage 2 — CPT & Exp 1 (Q1)** | LoRA CPT (`r=32, alpha=64`). Matched 15M ablation proved `75/25` is optimal (`+0.06%` EN drift vs. `+8.73%` at `100/0`). Scaling `75/25` to 50M cut Urdu Val PPL **`12.602 → 4.412` (−65.0%)** with only `+1.85%` EN drift (`13.702`). | **[STAGE2.md](STAGE2.md)** |
| **Stage 3 — SFT & Exp 2 (Q2)** | Controlled `CPT → SFT` vs. `Direct SFT` (`28.5K` rows, 2 epochs). Fixed base-model `<\|im_end\|>` bug via `--train-chat-tokens` (`1,792` extra weights; near-duplicates `2,256 → 1`), dropping stray artifacts `68% → 0%` and Urdu SFT loss `0.8904 → 0.6084`. | **[STAGE3.md](STAGE3.md)** · **[BUG_IN_STAGE_3_AND_4.md](BUG_IN_STAGE_3_AND_4.md)** |
| **Stage 4 — Evaluation & Hosting** | Graded all 4 models on **60 contamination-checked prompts** (`openai/gpt-oss-120b`, 1–5 rubric): **`Qalam-0.5B` = `3.396`** vs. Official `Instruct` = `2.763` (**39–9 wins**, `+0.633`, 95% CI `[+0.371, +0.904]`), zero EN forgetting (`4.117`), **#1 on Translation (`3.075`)**, and **−45.0% Urdu PPL** vs. `Direct SFT`. | **[STAGE4.md](STAGE4.md)** |

---

## Key Project Deliverables & Links

- **GitHub Repository:** https://github.com/furqanahmadbasra/llm_project_sem7
- **Technical Report (11-Page PDF + LaTeX):**
  - PDF: [report/Qalam_0.5B_Technical_Report_Group01.pdf](report/Qalam_0.5B_Technical_Report_Group01.pdf)
  - LaTeX Source: [report/Qalam_0.5B_Technical_Report_Group01.tex](report/Qalam_0.5B_Technical_Report_Group01.tex)
- **Hosted Model Weights (Public on Hugging Face Hub):**
  - **Main Final Model (`CPT → SFT`):** https://huggingface.co/furqanahmadbasra/qalam-0.5b-sft
  - **Stage 2 CPT Model (`50M, 75/25`):** https://huggingface.co/furqanahmadbasra/qalam-0.5b-cpt
  - **Exp 2 Baseline (`Direct SFT`, No CPT):** https://huggingface.co/furqanahmadbasra/qalam-0.5b-direct-sft
- **Interactive Bilingual Demo:** [app/demo.py](app/demo.py) (local/offline CPU & GPU) · [notebooks/05_live_demo_colab.ipynb](notebooks/05_live_demo_colab.ipynb) (free Colab T4 GPU with public link)

---

## How to Run This Project

### 1. Clone & Set Up Environment (Python 3.12)

```bash
git clone https://github.com/furqanahmadbasra/llm_project_sem7.git
cd llm_project_sem7
```

Create a virtual environment and install **one** requirements file matching your machine:

| Machine / Use Case | Requirements File |
| :--- | :--- |
| Laptop or desktop without an NVIDIA GPU | `requirements-cpu.txt` |
| NVIDIA GPU (CUDA 12.8 compatible) | `requirements-nvidia.txt` |
| Stage 1 preprocessing only | `requirements-preprocess.txt` |

```bash
# Using venv + pip (works on Windows PowerShell, macOS, and Linux)
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements-cpu.txt
```

*(Optional)* Copy `.env.example` to `.env` if you plan to run Stage 4 LLM-as-a-Judge grading or push to Hugging Face Hub. Never commit `.env`.

---

### 2. Run the Live Bilingual Demo (Fastest Way to Try Qalam-0.5B)

#### Option A — Run Locally on Your Machine (CPU or GPU, Online or Offline)
```bash
python -m app.demo --preload --port 7860
```
Then open **`http://127.0.0.1:7860`** in your browser.
- **First run:** Downloads `furqanahmadbasra/qalam-0.5b-sft` (~942 MB) once into cache/local storage.
- **Offline mode:** Use the **Download models** tab inside the app (or run `python -m app.download_models qalam instruct`) to save checkpoints under `downloads/models/`. After that, the app runs 100% offline (`HF_HUB_OFFLINE=1`).
- **Four built-in tabs:** **Chat** (streaming RTL Urdu + English), **Compare** (parallel side-by-side streaming of any two models), **Evaluation** (verified Stage 2–4 metrics & charts), and **Download models**.
- Full app options (remote Hugging Face Inference Endpoints, Colab bridge) are documented in **[app/README.md](app/README.md)**.

#### Option B — Run on Free Google Colab T4 GPU (Fastest Streaming + Public Link)
Open **[notebooks/05_live_demo_colab.ipynb](notebooks/05_live_demo_colab.ipynb)** in Google Colab, select a **T4 GPU** runtime, and click **Run all**. It clones this repo, loads `furqanahmadbasra/qalam-0.5b-sft` on GPU, and prints a public `https://....gradio.live` link.

---

### 3. Reproduce the Training & Evaluation Pipeline (Stages 1–4)

Each stage can be run either from the command line or via its Colab notebook in `notebooks/`:

#### Stage 1 — Data Audit, CPT Mixes & SFT Dataset ([STAGE1.md](STAGE1.md))
```bash
python -m src.preprocess.audit_urdu_corpus --a1-dir "data/text_data" --out outputs/metrics/urdu_corpus_audit.json
python -m src.preprocess.build_cpt_datasets --a1-dir "data/text_data" --out-dir "qalam_data/cpt"
python -m src.preprocess.prepare_sft_dataset --out-dir "qalam_data/sft"
```

#### Stage 2 — Continual Pre-Training & Experiment 1 ([STAGE2.md](STAGE2.md))
```bash
python -m src.train.train_cpt \
  --train-file "qalam_data/cpt/cpt_main_ur75_en25_50m.jsonl" \
  --val-ur-file "qalam_data/cpt/val_ur.jsonl" \
  --val-en-file "qalam_data/cpt/val_en.jsonl" \
  --output-dir "checkpoints/cpt_main_ur75_en25" \
  --run-name "cpt_main_ur75_en25" --merge-and-save
```
*(Or run [notebooks/02_cpt_training_colab.ipynb](notebooks/02_cpt_training_colab.ipynb) on Colab T4/L4.)*

#### Stage 3 — Supervised Fine-Tuning & Experiment 2 ([STAGE3.md](STAGE3.md))
Always pass `--train-chat-tokens` when fine-tuning a raw `Qwen2.5` base model (see [BUG_IN_STAGE_3_AND_4.md](BUG_IN_STAGE_3_AND_4.md)):
```bash
# Main Qalam-0.5B (CPT -> SFT)
python -m src.train.train_sft \
  --base-model "checkpoints/cpt_main_ur75_en25/merged" \
  --train-file "qalam_data/sft/sft_train.jsonl" \
  --val-file "qalam_data/sft/sft_val.jsonl" \
  --output-dir "checkpoints/qalam_cpt_sft" \
  --run-name "cpt_plus_sft" --train-chat-tokens --merge-and-save

# Experiment 2 Baseline (Direct SFT, No CPT)
python -m src.train.train_sft \
  --base-model "Qwen/Qwen2.5-0.5B" \
  --train-file "qalam_data/sft/sft_train.jsonl" \
  --val-file "qalam_data/sft/sft_val.jsonl" \
  --output-dir "checkpoints/qalam_direct_sft" \
  --run-name "direct_sft" --train-chat-tokens --merge-and-save
```
*(Or run [notebooks/03_sft_training_colab.ipynb](notebooks/03_sft_training_colab.ipynb) on Colab L4/A100.)*

#### Stage 4 — Perplexity & LLM-as-a-Judge Evaluation ([STAGE4.md](STAGE4.md))
```bash
# Held-out Urdu & English perplexity
python -m src.eval.eval_perplexity \
  --model-path "furqanahmadbasra/qalam-0.5b-sft" \
  --eval-files "qalam_data/cpt/val_ur.jsonl" "qalam_data/cpt/val_en.jsonl" "qalam_data/cpt/test_ur.jsonl" \
  --out outputs/metrics/ppl_qalam_sft.json

# 60-prompt bilingual LLM-as-a-Judge evaluation (requires JUDGE_API_KEY in env)
python -m src.eval.eval_llm_judge \
  --prompts data/eval/development.jsonl \
  --model-path "furqanahmadbasra/qalam-0.5b-sft" \
  --out outputs/metrics/judge_cpt_sft.json
```
*(Or run [notebooks/04_evaluation_colab.ipynb](notebooks/04_evaluation_colab.ipynb) on Colab.)*

---

### 4. Regenerate the Technical Report (PDF & LaTeX)

```bash
python scripts/collect_report_artifacts.py
python scripts/generate_report_pdf.py
```
This refreshes [report/Qalam_0.5B_Technical_Report_Group01.pdf](report/Qalam_0.5B_Technical_Report_Group01.pdf) and [report/Qalam_0.5B_Technical_Report_Group01.tex](report/Qalam_0.5B_Technical_Report_Group01.tex) directly from the archived stage outputs.

---

## Repository Layout

```text
Qalam-0.5B/
├── README.md                         # Project overview & complete run instructions
├── STAGE1.md                         # Stage 1 data curation, token stats & manifest guide
├── STAGE2.md                         # Stage 2 CPT results, Experiment 1 (Q1) & Drive guide
├── STAGE3.md                         # Stage 3 SFT results (Fixed v2), Experiment 2 (Q2)
├── STAGE4.md                         # Stage 4 LLM-as-a-Judge results, failure analysis & HF links
├── BUG_IN_STAGE_3_AND_4.md           # Root-cause postmortem of the <|im_end|> stop-token fix
├── DRIVE.md                          # Complete Google Drive folder map (LLM-Project/)
├── configs/
│   └── project_config.py             # Shared model IDs, paths, token budgets, ratios, LoRA defaults
├── src/
│   ├── chat_output.py                # ChatML stop-token decoding & ending diagnostics
│   ├── preprocess/                   # normalize.py, audit_urdu_corpus.py, build_cpt_datasets.py, prepare_sft_dataset.py
│   ├── train/                        # train_cpt.py, train_sft.py (--train-chat-tokens)
│   └── eval/                         # eval_perplexity.py, eval_llm_judge.py, build_benchmark.py, audit_benchmark.py
├── app/                              # Modular Gradio 5.50 bilingual demo (Chat, Compare, Evaluation, Download)
├── notebooks/
│   ├── 01_prepare_cpt_data_colab.ipynb
│   ├── 02_cpt_training_colab.ipynb
│   ├── 03_sft_training_colab.ipynb
│   ├── 04_evaluation_colab.ipynb
│   ├── 05_live_demo_colab.ipynb      # Free Colab T4 GPU live demo runner (--share)
│   └── runned_stages_all/            # Archived executed notebooks & verified evaluation bundles
├── scripts/                          # collect_report_artifacts.py, generate_report_pdf.py, deploy_hf_space.py
├── report/                           # Final 11-page PDF, Overleaf-ready .tex, figures & verified_metrics.json
├── outputs/                          # Verified logs, metrics CSVs/JSONs & plots
├── data/eval/                        # Evaluation prompt templates, manifests & contamination audit README
└── docs/                             # PROJECT_PHASES.md, TEAM_WORKFLOW.md & project specification
```

> **Note:** Large raw datasets, model weights, local caches (`downloads/`), and `.env` secrets are gitignored. All three final models are publicly hosted on Hugging Face under **`furqanahmadbasra`**, and full intermediate archives live on Google Drive (`LLM-Project/`, mapped in [DRIVE.md](DRIVE.md)).
