"""
Deploy the Qalam-0.5B bilingual Gradio demo to Hugging Face Spaces (ZeroGPU compatible).

Usage (PowerShell):
    $env:HF_WRITE_TOKEN="hf_..."
    python scripts/deploy_hf_space.py --repo-id adeelnustllm/Qalam-0.5B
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

Live interactive demo for **Qalam-0.5B** (`furqanahmadbasra/qalam-0.5b-sft`), a compact 0.5B-parameter bilingual Urdu–English model adapted from `Qwen/Qwen2.5-0.5B` via Continual Pre-Training (50M tokens, 75% Urdu / 25% English) and Supervised Fine-Tuning (28,500 ChatML conversations with trainable `<|im_start|>`/`<|im_end|>` boundary tokens).

- **Chat:** Warm editorial beige UI with automatic Urdu RTL + English LTR typography.
- **Compare models:** Run the exact same prompt on `Qalam-0.5B` vs. `Qwen2.5-0.5B-Instruct` or `Direct SFT`.
- **Evaluation:** Verified Stage 2 Perplexity, Stage 4 60-prompt LLM-as-a-Judge scores (`3.396` vs. Instruct `2.763`, 39–9 wins), and task chart.
"""

SPACE_APP_PY = '''"""Hugging Face Spaces entrypoint for Qalam-0.5B (ZeroGPU safe)."""

import os
import threading
import time
from collections import OrderedDict

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

import spaces
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import app.inference as _inf
from app.config import DEFAULT_SYSTEM_PROMPT, MODEL_REGISTRY
from app.remote import LOCAL, stream_hosted_reply
from src.chat_output import ChatEndProcessor

_CPU_CACHE: OrderedDict[str, tuple] = OrderedDict()
_CACHE_LOCK = threading.Lock()
_GPU_LOCK = threading.Lock()
_MAX_CACHED = 2


def _get_bundle(repo_id: str, raw_endings: bool = False):
    with _CACHE_LOCK:
        if repo_id in _CPU_CACHE:
            _CPU_CACHE.move_to_end(repo_id)
            return _CPU_CACHE[repo_id]
        if len(_CPU_CACHE) >= _MAX_CACHED:
            _CPU_CACHE.popitem(last=False)

        tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            dtype=torch.bfloat16,
            trust_remote_code=False,
        )
        model.eval()

        vocab = tokenizer.get_vocab()
        stop_ids = [vocab[t] for t in ("<|im_end|>", "<|endoftext|>") if t in vocab]
        if not stop_ids and tokenizer.eos_token_id is not None:
            stop_ids = [tokenizer.eos_token_id]

        processors = []
        end_id = vocab.get("<|im_end|>")
        start_id = vocab.get("<|im_start|>")
        if not raw_endings and end_id is not None and start_id is not None:
            weight = model.get_output_embeddings().weight.detach()
            sim = torch.nn.functional.cosine_similarity(
                weight[start_id].float(), weight[end_id].float(), dim=0
            )
            if sim.item() > 0.9999:
                processors.append(ChatEndProcessor(end_id))

        bundle = (tokenizer, model, stop_ids, processors)
        _CPU_CACHE[repo_id] = bundle
        return bundle


@spaces.GPU(duration=60)
def _generate_on_gpu(
    repo_id: str,
    rendered_prompt: str,
    raw_endings: bool,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[str, str]:
    tokenizer, model, stop_ids, processors = _get_bundle(repo_id, raw_endings=raw_endings)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    inputs = tokenizer(rendered_prompt, return_tensors="pt", add_special_tokens=False).to(device)
    do_sample = float(temperature) > 0.01
    gen_kwargs = dict(
        **inputs,
        max_new_tokens=int(max_new_tokens),
        do_sample=do_sample,
        eos_token_id=stop_ids,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        logits_processor=processors or None,
    )
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)

    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            out = model.generate(**gen_kwargs)
    finally:
        if device == "cuda":
            model.to("cpu")
            torch.cuda.empty_cache()

    gen_ids = out[0][inputs.input_ids.shape[1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    elapsed = max(time.perf_counter() - t0, 1e-3)
    token_count = len(gen_ids)
    tps = token_count / elapsed
    mode_txt = f"sampled (T={temperature:.2f})" if do_sample else "greedy"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    status = f"{repo_id} | {token_count} tokens in {elapsed:.1f}s ({tps:.1f} tok/s) | {mode_txt} | {gpu_name}"
    return text, status


def _zerogpu_stream_reply(
    manager,
    model_choice: str,
    prompt: str,
    history: list | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.9,
    backend: str = LOCAL,
):
    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        yield "", "Enter a message in Urdu or English to generate a reply."
        return

    messages = []
    if (system_prompt or "").strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.extend(_inf._normalize_history(history))
    messages.append({"role": "user", "content": clean_prompt})

    if backend != LOCAL:
        yield from stream_hosted_reply(backend, model_choice, messages, int(max_new_tokens), temperature, top_p)
        return

    repo_id = manager.resolve_repo_id(model_choice)
    yield "", f"Loading {model_choice}..."
    tokenizer, _, _, _ = _get_bundle(repo_id, raw_endings=manager.raw_endings)
    if getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        rendered = f"{system_prompt}\\nUser: {clean_prompt}\\nAssistant:"

    yield "", "Generating on ZeroGPU..."
    with _GPU_LOCK:
        text, status = _generate_on_gpu(
            repo_id,
            rendered,
            manager.raw_endings,
            int(max_new_tokens),
            float(temperature),
            float(top_p),
        )
    yield text, status


# Patch stream_reply BEFORE importing tab modules so ZeroGPU is used without altering app/tabs/
_inf.stream_reply = _zerogpu_stream_reply

from app.demo import build_app

demo = build_app(preload=False, enable_downloads=False)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        show_api=True,
    )
'''

SPACE_REQUIREMENTS = """spaces
torch>=2.5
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

    # Copy shared config, chat_output helper, evaluation chart, and category CSV for meter bars
    for rel in (
        "configs/__init__.py",
        "configs/project_config.py",
        "src/__init__.py",
        "src/chat_output.py",
        "outputs/plots/stage4_tasks.png",
        "outputs/metrics/stage4_dev60_by_category.csv",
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
    parser = argparse.ArgumentParser(description="Deploy Qalam-0.5B to a Hugging Face ZeroGPU Gradio Space.")
    parser.add_argument("--repo-id", type=str, default="adeelnustllm/Qalam-0.5B")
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
