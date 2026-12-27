"""
Qalam-0.5B Bilingual (Urdu–English) Interactive Demo (Deliverable 4).

Usage:
    python -m app.demo
    python -m app.demo --model-path furqanahmadbasra/qalam-0.5b-sft --port 7860
    python -m app.demo --share
"""

from __future__ import annotations

import argparse
import os

import gradio as gr

from app.config import CPT_MODEL_URL, MODEL_REGISTRY
from app.inference import ModelManager
from app.remote import COLAB, HUGGING_FACE, LOCAL, inference_choices
from app.tabs.benchmark_tab import build_benchmark_tab
from app.tabs.chat_tab import build_chat_tab
from app.tabs.compare_tab import build_compare_tab
from app.tabs.download_tab import build_download_tab
from app.theme import build_theme, load_css


def _published_models_html() -> str:
    sft_url = MODEL_REGISTRY["qalam_sft"].hf_url
    direct_url = MODEL_REGISTRY["direct_sft"].hf_url
    links = f"""
    <a href="{sft_url}" target="_blank" rel="noopener">Qalam · CPT + SFT</a>
    <a href="{CPT_MODEL_URL}" target="_blank" rel="noopener">CPT checkpoint</a>
    <a href="{direct_url}" target="_blank" rel="noopener">Direct SFT</a>
    """
    return f"""
    <nav class="qalam-links qalam-links-desktop" aria-label="Published models">
      <span>Published models</span>
      {links}
    </nav>
    <details class="qalam-links-mobile">
      <summary>Published models</summary>
      <nav class="qalam-links" aria-label="Published models">{links}</nav>
    </details>
    """


INFERENCE_HELP = {
    LOCAL: "Runs on the machine hosting this app.",
    HUGGING_FACE: "Sends prompts and chat history to a Hugging Face inference service.",
    COLAB: "Sends prompts and chat history to the running Colab demo.",
}

DISABLE_HOSTED_INFERENCE = """
() => {
    const forceLight = () => {
        document.documentElement.classList.remove('dark');
        document.body.classList.remove('dark');
        document.documentElement.style.colorScheme = 'light';
        if (window.self !== window.top) {
            document.body.classList.add('qalam-embedded');
        }
    };
    const urduRe = /[\\u0600-\\u06FF\\u0750-\\u077F\\uFB50-\\uFDFF\\uFE70-\\uFEFF]/g;
    const latinRe = /[A-Za-z]/g;
    const detectRtl = (txt) => {
        if (!txt) return false;
        const u = (txt.match(urduRe) || []).length;
        const l = (txt.match(latinRe) || []).length;
        return u > 0 && u >= l;
    };
    const applyBidi = () => {
        document.querySelectorAll('.qalam-chat-box .message').forEach((el) => {
            const txt = (el.textContent || '').trim();
            const isUrdu = detectRtl(txt);
            el.classList.toggle('is-rtl', isUrdu);
            el.setAttribute('dir', isUrdu ? 'rtl' : 'ltr');
            if (isUrdu) el.setAttribute('lang', 'ur');
            else el.removeAttribute('lang');
        });
        document.querySelectorAll('.qalam-input textarea, .qalam-compare-out textarea').forEach((el) => {
            const val = (el.value || '').trim();
            const isUrdu = detectRtl(val);
            el.classList.toggle('is-rtl', isUrdu);
            el.setAttribute('dir', isUrdu ? 'rtl' : 'ltr');
            if (!el.dataset.qalamBidiBound) {
                el.dataset.qalamBidiBound = '1';
                el.addEventListener('input', applyBidi);
            }
        });
    };
    const selector = '.qalam-backend input[type="radio"][value="Hugging Face"]';
    const sync = () => {
        forceLight();
        const option = document.querySelector(selector);
        if (option) option.disabled = true;
        applyBidi();
    };
    sync();
    new MutationObserver(sync).observe(document.body, {childList: true, subtree: true, characterData: true});
}
"""


def build_app(
    model_path: str | None = None,
    raw_endings: bool = False,
    preload: bool = False,
    enable_downloads: bool = False,
) -> gr.Blocks:
    manager = ModelManager(
        max_cached=2,
        custom_default_path=model_path,
        raw_endings=raw_endings,
    )
    if preload:
        manager.get(MODEL_REGISTRY["qalam_sft"].label)
    sections = [("Chat", "chat"), ("Compare", "compare"), ("Evaluation", "evaluation")]
    if enable_downloads:
        sections.append(("Download models", "downloads"))

    with gr.Blocks(
        title="Qalam-0.5B — Bilingual Urdu–English Assistant",
        theme=build_theme(),
        head=f"<style>{load_css()}</style>",
        js=DISABLE_HOSTED_INFERENCE,
        fill_width=True,
    ) as demo:
        with gr.Row(elem_classes=["qalam-workspace"]):
            with gr.Column(min_width=0, elem_classes=["qalam-sidebar"]):
                gr.HTML(
                    '<header class="qalam-brand">'
                    '<span lang="ur" dir="rtl" aria-hidden="true">قلم</span><h1>Qalam-0.5B</h1>'
                    "</header>",
                    container=False,
                )
                navigation = gr.Radio(
                    sections,
                    value="chat", label="Workspace", show_label=False, container=False, min_width=0,
                    elem_classes=["qalam-navigation"],
                )
                with gr.Column(min_width=0, elem_classes=["qalam-inference"]):
                    backend = gr.Radio(
                        inference_choices(), value=LOCAL, label="Inference", min_width=0,
                        elem_classes=["qalam-backend"],
                    )
                    backend_help = gr.Markdown(INFERENCE_HELP[LOCAL], elem_classes=["qalam-backend-help"])
                gr.HTML(_published_models_html(), container=False, elem_classes=["qalam-published"])

            with gr.Tabs(selected="chat", elem_classes=["qalam-tabs"]) as tabs:
                with gr.Tab("Chat", id="chat", elem_classes=["qalam-tool-tab"]):
                    build_chat_tab(manager, backend)
                with gr.Tab("Compare models", id="compare", elem_classes=["qalam-tool-tab"]):
                    build_compare_tab(manager, backend)
                with gr.Tab("Evaluation", id="evaluation", elem_classes=["qalam-evaluation-tab"]):
                    build_benchmark_tab()
                if enable_downloads:
                    with gr.Tab("Download models", id="downloads", elem_classes=["qalam-evaluation-tab"]):
                        build_download_tab()

        navigation.change(
            lambda page: gr.Tabs(selected=page), navigation, tabs, queue=False, api_name=False,
        )
        backend.change(
            INFERENCE_HELP.__getitem__, backend, backend_help, queue=False, api_name=False,
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Qalam-0.5B bilingual Gradio demo.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=os.getenv("QALAM_MODEL_PATH") or None,
        help="Optional local path or HF repo override for Qalam-0.5B.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "7860")))
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    parser.add_argument("--preload", action="store_true", help="Load Qalam-0.5B before opening the UI.")
    parser.add_argument(
        "--raw-endings",
        action="store_true",
        help="Disable legacy turn-ending fallback processor.",
    )
    args = parser.parse_args()

    demo = build_app(
        model_path=args.model_path,
        raw_endings=args.raw_endings,
        preload=args.preload,
        enable_downloads=not args.share and args.host in ("127.0.0.1", "localhost", "::1"),
    )
    demo.queue(default_concurrency_limit=2).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_api=False,
    )


if __name__ == "__main__":
    main()
