"""Tab 1: Streaming bilingual (Urdu–English) chat workspace."""

from __future__ import annotations

from contextlib import closing

import gradio as gr

from app.config import DEFAULT_SYSTEM_PROMPT, MODEL_REGISTRY, STARTER_PROMPTS
from app.inference import ModelManager, stream_reply
from app.remote import LOCAL
from app.tabs import bind_settings_toggle


def build_chat_tab(manager: ModelManager, backend: gr.Radio) -> None:
    model_labels = [spec.label for spec in MODEL_REGISTRY.values()]
    default_label = MODEL_REGISTRY["qalam_sft"].label

    with gr.Row(elem_classes=["qalam-toolbar"]):
        chat_heading = gr.Markdown(f"## Chat — {default_label}", elem_classes=["qalam-heading"])
        clear_btn = gr.Button("Clear chat", size="sm", min_width=0)
        settings_btn = gr.Button("Settings", size="sm", min_width=0)

    with gr.Row(elem_classes=["qalam-tool-layout"]):
        with gr.Column(min_width=0, elem_classes=["qalam-conversation"]):
            chatbot = gr.Chatbot(
                label="Conversation",
                type="messages",
                height=None,
                show_label=False,
                container=False,
                elem_classes=["qalam-chat-box"],
                placeholder=(
                    '<div class="qalam-empty"><h3>Start a conversation</h3>'
                    '<p>Ask a question, summarize text, or translate between Urdu and English.</p></div>'
                ),
                show_copy_button=True,
            )

            with gr.Column(min_width=0, elem_classes=["qalam-composer"]):
                with gr.Row(elem_classes=["qalam-composer-row"]):
                    prompt_box = gr.Textbox(
                        label="Message",
                        placeholder="Write a message",
                        show_label=False,
                        container=False,
                        lines=1,
                        max_lines=5,
                        min_width=0,
                        elem_classes=["qalam-input"],
                    )
                    send_btn = gr.Button("Send", variant="primary", min_width=0)

                with gr.Row(elem_classes=["qalam-starters"]):
                    starter_buttons = [
                        (gr.Button(title, size="sm", min_width=0, elem_classes=["qalam-starter-btn"]), text)
                        for title, text in STARTER_PROMPTS
                    ]
                telemetry = gr.Markdown(elem_classes=["qalam-telemetry"])

        with gr.Column(min_width=0, visible=False, elem_classes=["qalam-settings"]) as settings:
            gr.Markdown("### Model settings", elem_classes=["qalam-panel-title"])
            model_select = gr.Dropdown(
                choices=model_labels,
                value=default_label,
                label="Active model",
                interactive=True,
                min_width=0,
            )
            max_tokens = gr.Slider(minimum=32, maximum=512, value=256, step=32, label="Max output tokens")
            temperature = gr.Slider(
                minimum=0.0, maximum=1.0, value=0.0, step=0.05,
                label="Temperature", info="0 uses greedy decoding locally.",
            )
            top_p = gr.Slider(
                minimum=0.5, maximum=1.0, value=0.9, step=0.05,
                label="Top-p", info="Applies above zero temperature.",
            )
            sys_prompt = gr.Textbox(label="System prompt", value=DEFAULT_SYSTEM_PROMPT, lines=6, max_lines=8)

    def respond(
        user_text: str, history: list[dict], model_name: str, sys_text: str,
        max_tok: int, temp: float, p_val: float, backend: str = LOCAL,
    ):
        clean = (user_text or "").strip()
        if not clean:
            yield history, "", "Enter a message in Urdu or English first."
            return

        prior = list(history or [])
        updated = prior + [{"role": "user", "content": clean}, {"role": "assistant", "content": ""}]
        yield updated, "", f"Starting {model_name} · {backend}…"

        try:
            with closing(stream_reply(
                manager=manager,
                model_choice=model_name,
                prompt=clean,
                history=prior,
                system_prompt=sys_text,
                max_new_tokens=max_tok,
                temperature=temp,
                top_p=p_val,
                backend=backend,
            )) as stream:
                for partial, status in stream:
                    updated[-1] = {"role": "assistant", "content": partial}
                    yield updated, gr.skip(), status
        except Exception as exc:
            updated[-1] = {"role": "assistant", "content": f"Generation failed: {exc}"}
            yield updated, gr.skip(), f"Error: {exc}"

    inputs = [prompt_box, chatbot, model_select, sys_prompt, max_tokens, temperature, top_p, backend]
    outputs = [chatbot, prompt_box, telemetry]

    bind_settings_toggle(settings_btn, settings)
    model_select.change(
        fn=lambda m: f"## Chat — {m}",
        inputs=model_select,
        outputs=chat_heading,
        queue=False,
    )
    send = gr.on(
        [send_btn.click, prompt_box.submit],
        fn=respond, inputs=inputs, outputs=outputs,
        api_name="respond", show_progress="hidden", trigger_mode="once",
        concurrency_id="chat", concurrency_limit=1,
    )
    clear_btn.click(
        fn=lambda: ([], "", "Conversation cleared."),
        inputs=None,
        outputs=outputs,
        cancels=[send],
        concurrency_id="chat", concurrency_limit=1, show_progress="hidden", api_name=False,
    )

    for btn, text in starter_buttons:
        btn.click(fn=lambda t=text: t, inputs=None, outputs=prompt_box, queue=False, api_name=False)
