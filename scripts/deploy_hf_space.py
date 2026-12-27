"""
Deploy the Qalam-0.5B bilingual Gradio demo + remote inference server to Hugging Face Spaces.

Usage (PowerShell):
    $env:HF_WRITE_TOKEN="hf_..."
    python scripts/deploy_hf_space.py --repo-id furqanahmadbasra/qalam-0.5b-demo
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]

SPACE_README = """---
title: Qalam-0.5B Bilingual Assistant
emoji: ✒️
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.50.0
python_version: 3.12
app_file: app.py
pinned: false
license: apache-2.0
models:
  - furqanahmadbasra/qalam-0.5b-sft
  - furqanahmadbasra/qalam-0.5b-cpt
  - furqanahmadbasra/qalam-0.5b-direct-sft
---

# Qalam-0.5B — Bilingual Urdu–English Assistant

Live interactive demo and remote inference endpoint for **Qalam-0.5B** (`furqanahmadbasra/qalam-0.5b-sft`), a compact 0.5B-parameter bilingual Urdu–English model adapted from `Qwen/Qwen2.5-0.5B` via Continual Pre-Training (50M tokens, 75% Urdu / 25% English) and Supervised Fine-Tuning (28,500 ChatML conversations with trainable `<|im_start|>`/`<|im_end|>` boundary tokens).

- **Tab 1 — Chat:** Streaming Urdu & English chat with automatic RTL typography and decoding controls.
- **Tab 2 — Compare models:** Run the exact same prompt live on `Qalam-0.5B` vs. `Qwen2.5-0.5B-Instruct` or `Direct SFT`.
- **Tab 3 — Evaluation:** Verified Stage 2 Perplexity, Stage 4 60-prompt LLM-as-a-Judge scores (`3.396` vs. Instruct `2.763`, 39–9 wins), and task chart.
"""

SPACE_APP_PY = """\"\"\"Hugging Face Spaces entrypoint for Qalam-0.5B (UI + remote Gradio API).\"\"\"

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

from app.demo import build_app

demo = build_app(preload=True)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        show_api=True,
    )
"""

SPACE_REQUIREMENTS = """torch>=2.5
transformers>=5.0,<6
huggingface-hub>=0.27
accelerate>=1.0
"""


def stage_space_bundle(stage_dir: Path) -> None:
    (stage_dir / "README.md").write_text(SPACE_README.strip() + "\n", encoding="utf-8")
    (stage_dir / "app.py").write_text(SPACE_APP_PY, encoding="utf-8")
    (stage_dir / "requirements.txt").write_text(SPACE_REQUIREMENTS, encoding="utf-8")

    # Copy modular app/ package (skip __pycache__)
    shutil.copytree(
        ROOT / "app",
        stage_dir / "app",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    # Copy minimal shared config and chat_output helper
    for rel in (
        "configs/__init__.py",
        "configs/project_config.py",
        "src/__init__.py",
        "src/chat_output.py",
        "outputs/plots/stage4_tasks.png",
    ):
        src_path = ROOT / rel
        if src_path.is_file():
            dst_path = stage_dir / rel
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst_path)
        elif rel.endswith("__init__.py"):
            dst_path = stage_dir / rel
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            dst_path.write_text("", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy Qalam-0.5B to a Hugging Face Gradio Space.")
    parser.add_argument("--repo-id", type=str, default="furqanahmadbasra/qalam-0.5b-demo")
    args = parser.parse_args()

    token = (os.getenv("HF_WRITE_TOKEN") or os.getenv("HF_TOKEN") or "").strip()
    if not token:
        raise SystemExit("Set HF_WRITE_TOKEN (a Hugging Face Write token) in your environment first.")

    api = HfApi(token=token)
    user = api.whoami()["name"]
    print(f"[AUTH] Logged in to Hugging Face as: {user}")

    with tempfile.TemporaryDirectory(prefix="qalam_space_") as tmp:
        stage_dir = Path(tmp)
        stage_space_bundle(stage_dir)
        files = sorted(str(p.relative_to(stage_dir)) for p in stage_dir.rglob("*") if p.is_file())
        print(f"[STAGE] Bundled {len(files)} files: {files}")

        api.create_repo(
            repo_id=args.repo_id,
            repo_type="space",
            space_sdk="gradio",
            exist_ok=True,
        )
        print(f"[UPLOAD] Deploying to https://huggingface.co/spaces/{args.repo_id} ...")
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=args.repo_id,
            repo_type="space",
            delete_patterns=["*"],
        )
        runtime = api.get_space_runtime(args.repo_id)
        print(f"[OK] Deployed! Space URL: https://huggingface.co/spaces/{args.repo_id}")
        print(f"[RUNTIME] Stage={runtime.stage} | Hardware={runtime.hardware}")


if __name__ == "__main__":
    main()
