"""Tab 2: Live side-by-side comparison across Qalam-0.5B and baselines."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing
from queue import Queue
from threading import Event, Thread

import gradio as gr

from app.config import COMPARE_PRESETS, DEFAULT_SYSTEM_PROMPT, MODEL_REGISTRY
from app.inference import ModelManager, stream_reply
from app.remote import LOCAL, inference_choices
from app.tabs import bind_settings_toggle

SIDEBAR_INFERENCE = "sidebar"


def stream_comparison(
    manager: ModelManager,
    prompt: str,
    runs: tuple[tuple[str, str], tuple[str, str]],
    max_tokens: int,
) -> Iterator[tuple[str, str, str, str]]:
    """Run the two streams independently and update each card as chunks arrive."""
    results = [("", f"Starting {model} · {location}…") for model, location in runs]
    updates: Queue[tuple[int, tuple[str, str] | None]] = Queue()
    stopped = Event()
    yield results[0] + results[1]

    def generate(index: int, model: str, location: str) -> None:
        reply = ""
        try:
            with closing(stream_reply(
                manager=manager,
                model_choice=model,
                prompt=prompt,
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                max_new_tokens=max_tokens,
                temperature=0.0,
                backend=location,
            )) as stream:
                for reply, status in stream:
                    if stopped.is_set():
                        break
                    updates.put((index, (reply, status)))
        except Exception as exc:
            updates.put((index, (reply or "No reply generated.", f"{location} · Error: {exc}")))
        finally:
            updates.put((index, None))

    remaining = len(runs)
    try:
        for index, (model, location) in enumerate(runs):
            Thread(target=generate, args=(index, model, location), daemon=True).start()
        while remaining:
            index, update = updates.get()
            if update is None:
                remaining -= 1
            else:
                results[index] = update
                yield results[0] + results[1]
    finally:
        stopped.set()


def build_compare_tab(manager: ModelManager, backend: gr.Radio) -> None:
    model_labels = [spec.label for spec in MODEL_REGISTRY.values()]
    left_default = MODEL_REGISTRY["qalam_sft"].label
    right_default = MODEL_REGISTRY["instruct"].label

    with gr.Row(elem_classes=["qalam-toolbar"]):
        gr.Markdown("## Compare models", elem_classes=["qalam-heading"])
        clear_btn = gr.Button("Clear", size="sm", min_width=0)
        settings_btn = gr.Button("Settings", size="sm", min_width=0)

    with gr.Row(elem_classes=["qalam-tool-layout"]):
        with gr.Column(min_width=0, elem_classes=["qalam-compare"]):
            with gr.Column(min_width=0, elem_classes=["qalam-panel", "qalam-compare-form"]):
                with gr.Row(elem_classes=["qalam-composer-row"]):
                    prompt_input = gr.Textbox(
                        label="Shared prompt", show_label=False, container=False,
                        placeholder="Write one prompt for both models",
                        lines=1, max_lines=5, min_width=0, elem_classes=["qalam-input"],
                    )
                    compare_btn = gr.Button("Compare", variant="primary", min_width=0)
                with gr.Row(elem_classes=["qalam-starters"]):
                    preset_buttons = [
                        (gr.Button(title, size="sm", min_width=0, elem_classes=["qalam-starter-btn"]), text)
                        for title, text in COMPARE_PRESETS
                    ]

            with gr.Row(elem_classes=["qalam-compare-results"]):
                with gr.Column(min_width=0, elem_classes=["qalam-panel", "qalam-result"]):
                    left_heading = gr.Markdown(f"### Model A — {left_default}", elem_classes=["qalam-panel-title"])
                    left_out = gr.Textbox(
                        label="Model A response", show_label=False, container=False, lines=4, max_lines=4,
                        interactive=False, placeholder="Model A’s reply will appear here.",
                        elem_classes=["qalam-compare-out"],
                    )
                    left_status = gr.Markdown(left_default, elem_classes=["qalam-telemetry"])

                with gr.Column(min_width=0, elem_classes=["qalam-panel", "qalam-result"]):
                    right_heading = gr.Markdown(f"### Model B — {right_default}", elem_classes=["qalam-panel-title"])
                    right_out = gr.Textbox(
                        label="Model B response", show_label=False, container=False, lines=4, max_lines=4,
                        interactive=False, placeholder="Model B’s reply will appear here.",
                        elem_classes=["qalam-compare-out"],
                    )
                    right_status = gr.Markdown(right_default, elem_classes=["qalam-telemetry"])

        with gr.Column(min_width=0, visible=False, elem_classes=["qalam-settings"]) as settings:
            gr.Markdown("### Comparison settings", elem_classes=["qalam-panel-title"])
            locations = [("Use sidebar", SIDEBAR_INFERENCE), *((mode, mode) for mode in inference_choices())]
            left_model = gr.Dropdown(choices=model_labels, value=left_default, label="Model A", min_width=0)
            left_location = gr.Dropdown(
                choices=locations, value=SIDEBAR_INFERENCE, label="Run Model A on", min_width=0,
            )
            right_model = gr.Dropdown(choices=model_labels, value=right_default, label="Model B", min_width=0)
            right_location = gr.Dropdown(
                choices=locations, value=SIDEBAR_INFERENCE, label="Run Model B on", min_width=0,
            )
            max_tokens = gr.Slider(minimum=32, maximum=512, value=256, step=32, label="Max output tokens", min_width=0)

    def run_comparison(
        prompt_text: str, m_left: str, m_right: str, max_tok: int, backend: str = LOCAL,
        backend_a: str = SIDEBAR_INFERENCE, backend_b: str = SIDEBAR_INFERENCE,
    ):
        clean = (prompt_text or "").strip()
        if not clean:
            yield gr.skip(), "Enter a prompt first.", gr.skip(), "Enter a prompt first."
            return

        location_a = backend if backend_a == SIDEBAR_INFERENCE else backend_a
        location_b = backend if backend_b == SIDEBAR_INFERENCE else backend_b
        yield from stream_comparison(manager, clean, ((m_left, location_a), (m_right, location_b)), max_tok)

    bind_settings_toggle(settings_btn, settings)
    comparison = gr.on(
        [compare_btn.click, prompt_input.submit],
        fn=run_comparison,
        inputs=[prompt_input, left_model, right_model, max_tokens, backend, left_location, right_location],
        outputs=[left_out, left_status, right_out, right_status],
        api_name="run_comparison", show_progress="hidden", trigger_mode="once",
        concurrency_id="compare", concurrency_limit=1,
    )
    clear_btn.click(
        fn=lambda left, right: ("", "", left, "", right),
        inputs=[left_model, right_model],
        outputs=[prompt_input, left_out, left_status, right_out, right_status],
        cancels=[comparison],
        concurrency_id="compare", concurrency_limit=1, show_progress="hidden", api_name=False,
    )
    gr.on(
        [left_model.change, right_model.change],
        fn=lambda left, right: (f"### Model A — {left}", f"### Model B — {right}", "", left, "", right),
        inputs=[left_model, right_model],
        outputs=[left_heading, right_heading, left_out, left_status, right_out, right_status],
        cancels=[comparison], concurrency_id="compare", concurrency_limit=1, show_progress="hidden", api_name=False,
    )

    for btn, text in preset_buttons:
        btn.click(fn=lambda t=text: t, inputs=None, outputs=prompt_input, queue=False, api_name=False)
