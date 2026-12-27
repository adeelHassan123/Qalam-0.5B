"""Local model downloads and saved paths."""

from functools import partial
from html import escape
from pathlib import Path

import gradio as gr

from app.config import MODEL_REGISTRY, ModelSpec
from app.download_models import local_model_path, save_model


def _saved_path(folder: Path | None) -> str:
    if folder is None:
        return ""
    return f'<div class="qalam-model-path"><span>Saved folder</span><code>{escape(str(folder))}</code></div>'


def _download(spec: ModelSpec, progress=gr.Progress()):
    progress(0, desc=f"Saving {spec.label}…")
    try:
        folder, outcome = save_model(spec)
    except (OSError, RuntimeError) as exc:
        folder = local_model_path(spec)
        outcome = f"Error: {exc}"
    return outcome, _saved_path(folder), gr.update(visible=folder is not None)


def build_download_tab() -> None:
    gr.Markdown(
        "## Download models\nSave models for offline Chat and Compare. Each model is about 1 GB.",
        elem_classes=["qalam-heading"],
    )
    with gr.Row(elem_classes=["qalam-download-grid"]):
        for spec in MODEL_REGISTRY.values():
            folder = local_model_path(spec)
            path_id = f"qalam-path-{spec.key}"
            with gr.Column(min_width=0, elem_classes=["qalam-panel", "qalam-download-card"]):
                gr.Markdown(f"### {spec.label}")
                status = gr.Markdown("Saved locally" if folder is not None else "Not saved", elem_classes=["qalam-telemetry"])
                path = gr.HTML(_saved_path(folder), elem_id=path_id, container=False)
                with gr.Row(elem_classes=["qalam-actions"]):
                    download = gr.Button("Download", variant="primary", min_width=0)
                    copy = gr.Button("Copy path", min_width=0, visible=folder is not None)
                copy.click(
                    fn=None, queue=False, api_name=False,
                    js=f'async () => {{ await navigator.clipboard.writeText(document.querySelector("#{path_id} code").textContent); }}',
                )
                download.click(
                    partial(_download, spec), outputs=[status, path, copy],
                    concurrency_limit=1, concurrency_id="model-download", api_name=False,
                )
