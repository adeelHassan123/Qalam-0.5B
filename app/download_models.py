"""Save the public demo checkpoints with python -m app.download_models."""

from __future__ import annotations

import argparse
import shutil
import sys
from fnmatch import fnmatchcase
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock, Timeout
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from app.config import MODEL_REGISTRY, ModelSpec
from configs.project_config import PROJECT_ROOT

DOWNLOAD_ROOT = PROJECT_ROOT / "downloads" / "models"
REQUIRED_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
MODEL_FILES = (
    *REQUIRED_FILES, "generation_config.json", "special_tokens_map.json", "added_tokens.json",
    "vocab.json", "merges.txt", "chat_template*.jinja", "LICENSE*",
)


def _has_model(folder: Path) -> bool:
    return all(path.is_file() and path.stat().st_size > 0 for path in (folder / name for name in REQUIRED_FILES))


def local_model_path(spec: ModelSpec) -> Path | None:
    folder = DOWNLOAD_ROOT / spec.repo_id
    return folder if _has_model(folder) else None


def save_model(spec: ModelSpec) -> tuple[Path, str]:
    destination = DOWNLOAD_ROOT / spec.repo_id
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(destination.parent / f".{destination.name}.lock", timeout=5):
            if _has_model(destination):
                return destination, "Already saved"
            if destination.exists():
                raise RuntimeError(f"Move the incomplete folder before retrying: {destination}")

            try:
                source = Path(snapshot_download(spec.repo_id, local_files_only=True, token=False))
            except LocalEntryNotFoundError:
                source = None
            outcome = "Copied from cache"
            if source is None or not _has_model(source):
                try:
                    source = Path(snapshot_download(spec.repo_id, allow_patterns=list(MODEL_FILES), token=False))
                except Exception as exc:
                    raise RuntimeError("Could not download from Hugging Face. Check your connection.") from exc
                outcome = "Downloaded from Hugging Face"
            if not _has_model(source):
                raise RuntimeError("The Hugging Face snapshot is missing model files.")

            with TemporaryDirectory(prefix=".qalam-", dir=destination.parent) as temporary:
                staged = Path(temporary) / "model"
                staged.mkdir()
                for file in source.iterdir():
                    if file.is_file() and any(fnmatchcase(file.name, pattern) for pattern in MODEL_FILES):
                        shutil.copy2(file, staged / file.name)
                staged.rename(destination)
            return destination, outcome
    except Timeout as exc:
        raise RuntimeError("This model is already being saved. Try again shortly.") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", metavar="MODEL", help=f"Choices: {', '.join(MODEL_REGISTRY)}")
    keys = parser.parse_args().models or ["qalam_sft"]
    for key in keys:
        if key not in MODEL_REGISTRY:
            parser.error(f"unknown model: {key}")

    status = 0
    for key in dict.fromkeys(keys):
        spec = MODEL_REGISTRY[key]
        try:
            path, outcome = save_model(spec)
            print(f"{outcome} — {spec.label}\n{path}", flush=True)
        except (OSError, RuntimeError) as exc:
            print(f"{spec.label}: {exc}", file=sys.stderr, flush=True)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
