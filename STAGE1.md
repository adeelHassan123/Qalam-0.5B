# Stage 1: Data Curation & Preprocessing (`Qalam-0.5B`)

**Status:** Complete & Verified (`seed = 42`)
**Reproducible Notebook:** [notebooks/01_prepare_cpt_data_colab.ipynb](notebooks/01_prepare_cpt_data_colab.ipynb)
**Preprocessing Scripts:** [src/preprocess/normalize.py](src/preprocess/normalize.py), [src/preprocess/audit_urdu_corpus.py](src/preprocess/audit_urdu_corpus.py), [src/preprocess/build_cpt_datasets.py](src/preprocess/build_cpt_datasets.py), [src/preprocess/prepare_sft_dataset.py](src/preprocess/prepare_sft_dataset.py)
**Saved Manifests:** [outputs/metrics/urdu_corpus_audit.json](outputs/metrics/urdu_corpus_audit.json), [outputs/metrics/dataset_manifest.json](outputs/metrics/dataset_manifest.json), [outputs/metrics/sft_manifest.json](outputs/metrics/sft_manifest.json)

---

## 1. What We Did in Stage 1

Stage 1 prepared clean, leakage-free datasets for both **Stage 2 (Continual Pre-Training)** and **Stage 3 (Supervised Fine-Tuning)** using `Qwen/Qwen2.5-0.5B`'s native Byte-Level BPE tokenizer (`151,665` active tokens).

1. **Urdu Corpus Audit & Hygiene Pass:** Audited our Assignment 1 Urdu splits (`train.txt`, `val.txt`, `test.txt`) with `Qwen2.5`'s tokenizer (`audit_urdu_corpus.py`). Cleaned leftover HTML tags, control characters, Unicode replacement characters (`U+FFFD`), short fragments (`< 150` chars), and boilerplate Wikipedia city stubs while preserving zero-width non-joiners (ZWNJ) needed for Urdu Nastaliq script shaping.
2. **Exact Token-Budget Mixing (Why Not Document Counts?):** Urdu averages **`3.12` Qwen2.5 tokens/word** versus **`~1.32`** in English. Mixing by document count or megabytes would silently skew the training ratio, so every CPT dataset was built by **exact Qwen2.5 token count**.
3. **English Replay Buffer (`FineWeb-Edu`):** Streamed clean educational English articles from `HuggingFaceFW/fineweb-edu` (`sample-10BT`) into a strictly disjoint **500K-token English validation set** (`val_en.jsonl`) and a **25M-token English training pool** (`pool_en_train.jsonl`).
4. **Controlled CPT Mixes:** Deterministically assembled (`seed=42`) three matched **15M-token** mixes for Experiment 1 (`100/0`, `75/25`, `50/50`) and one **50M-token** Main CPT mix (`75% Urdu / 25% English`, inside the required 20–30% English replay window), all SHA-256 checksummed in `dataset_manifest.json`.
5. **Bilingual ChatML SFT Dataset:** Combined **15,000** filtered Urdu instruction conversations (`large-traversaal/urdu-instruct`, dropping 1,187 low-Urdu-ratio rows and 73 short rows) with **15,000** English instruction conversations (`yahma/alpaca-cleaned`), formatted in Qwen2.5 ChatML with a shared bilingual system prompt, and split 95/5 (`seed=42`) into `28,500` train and `1,500` validation rows.

---

## 2. Verified Stage 1 Statistics

### A. Assignment 1 Urdu Corpus Audit (Qwen2.5 Tokenizer)

| Split | File Size | Docs Scanned | Tokens / Word | Tokens / MB | Est. Full Tokens | City Stubs / Short (<150 ch) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Train (`train.txt`)** | `1,912.47 MB` | `50,000` (sample) | `3.116` | `388,669` | `743,317,037` | `703 / 5,579` |
| **Val (`val.txt`)** | `19.49 MB` | `7,362` (full) | `3.119` | `389,352` | `7,588,470` | `107 / 816` |
| **Test (`test.txt`)** | `19.26 MB` | `7,363` (full) | `3.122` | `388,840` | `7,489,054` | `106 / 852` |

### B. Exact Token-Mixed CPT & SFT Datasets (Google Drive `LLM-Project/qalam_data/`)

| Dataset File | Role | Urdu / English Docs or Rows | Exact Total Tokens | Actual UR / EN % | Size |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `cpt/val_ur.jsonl` | Held-out Urdu Val PPL | `558 / 0` docs | `503,264` | `100.0% / 0.0%` | `1.34 MB` |
| `cpt/test_ur.jsonl` | Held-out Urdu Test PPL | `514 / 0` docs | `500,352` | `100.0% / 0.0%` | `1.32 MB` |
| `cpt/val_en.jsonl` | Held-out English Val PPL | `0 / 591` docs | `500,143` | `0.0% / 100.0%` | `2.27 MB` |
| `cpt/exp1_ur100_en0_15m.jsonl` | Exp 1A (Pure Urdu) | `16,066 / 0` docs | `15,004,083` | `100.0% / 0.0%` | `39.92 MB` |
| `cpt/exp1_ur75_en25_15m.jsonl` | Exp 1B (75/25 Replay) | `12,080 / 4,039` docs | `15,000,470` | `75.0% / 25.0%` | `46.82 MB` |
| `cpt/exp1_ur50_en50_15m.jsonl` | Exp 1C (50/50 Replay) | `7,974 / 8,406` docs | `15,000,875` | `50.0% / 50.0%` | `53.83 MB` |
| **`cpt/cpt_main_ur75_en25_50m.jsonl`** | **Main CPT Corpus** | **`39,717 / 14,055` docs** | **`50,006,494`** | **`75.0% / 25.0%`** | **`156.48 MB`** |
| `sft/sft_train.jsonl` | Bilingual ChatML SFT Train | `14,240 / 14,260` rows | `5,048,193` | `50.0% / 50.0%` | `24.07 MB` |
| `sft/sft_val.jsonl` | Bilingual ChatML SFT Val | `760 / 740` rows | `264,023` | `50.7% / 49.3%` | `1.26 MB` |

### Early Data Quality Observation
Spot-checking `large-traversaal/urdu-instruct` during Stage 1 flagged two quirks that later showed up directly in Stage 4 error analysis ([STAGE4.md](STAGE4.md)):
1. Some Urdu reasoning rows include literal English `Reasoning:` / `Answer:` prefixes.
2. The `translation` subset (`2,347` rows) is small and does not consist of clean parallel EN↔UR sentence pairs.

---

## 3. How to Reproduce Stage 1

```bash
# 1. Install lightweight preprocessing dependencies
pip install -r requirements-preprocess.txt

# 2. Audit raw Assignment 1 Urdu text splits
python -m src.preprocess.audit_urdu_corpus --a1-dir "data/text_data" --out outputs/metrics/urdu_corpus_audit.json

# 3. Stream FineWeb-Edu & build exact token-mixed CPT JSONLs
python -m src.preprocess.build_cpt_datasets --a1-dir "data/text_data" --out-dir "qalam_data/cpt"

# 4. Build bilingual ChatML SFT train/val JSONLs
python -m src.preprocess.prepare_sft_dataset --out-dir "qalam_data/sft"
```

Or run the complete Stage 1 pipeline on Google Colab using [notebooks/01_prepare_cpt_data_colab.ipynb](notebooks/01_prepare_cpt_data_colab.ipynb).

---

## 4. Next Stage
All Stage 1 outputs feed directly into **Stage 2: Continual Pre-Training (CPT) & Experiment 1** — see **[STAGE2.md](STAGE2.md)**.
