"""Warm editorial beige Gradio theme for Qalam-0.5B (low cognitive load, Urdu RTL + English LTR)."""

from pathlib import Path

import gradio as gr


def load_css() -> str:
    return Path(__file__).with_name("styles.css").read_text(encoding="utf-8")


def build_theme() -> gr.Theme:
    theme = gr.themes.Base(
        neutral_hue=gr.themes.colors.stone,
        radius_size=gr.themes.sizes.radius_md,
        font=["Inter", "DM Sans", "Segoe UI", "Noto Naskh Arabic", "sans-serif"],
        font_mono=["JetBrains Mono", "SF Mono", "Consolas", "monospace"],
    )
    tokens = {
        "body_background_fill": "var(--bg-main)",
        "body_text_color": "var(--text-primary)",
        "body_text_color_subdued": "var(--text-muted)",
        "background_fill_primary": "var(--bg-card)",
        "background_fill_secondary": "var(--bg-sidebar)",
        "panel_background_fill": "var(--bg-card)",
        "panel_border_color": "var(--border)",
        "block_background_fill": "var(--bg-card)",
        "block_border_color": "var(--border)",
        "block_label_background_fill": "var(--bg-card)",
        "block_label_text_color": "var(--text-muted)",
        "block_title_text_color": "var(--text-primary)",
        "block_info_text_color": "var(--text-muted)",
        "border_color_primary": "var(--border)",
        "border_color_accent": "var(--accent)",
        "input_background_fill": "var(--bg-card)",
        "input_background_fill_focus": "var(--bg-card)",
        "input_border_color": "var(--border)",
        "input_border_color_focus": "var(--accent)",
        "input_placeholder_color": "var(--text-placeholder)",
        "button_primary_background_fill": "var(--accent)",
        "button_primary_background_fill_hover": "var(--accent-hover)",
        "button_primary_text_color": "var(--text-on-accent)",
        "button_secondary_background_fill": "var(--bg-card)",
        "button_secondary_background_fill_hover": "var(--accent-soft)",
        "button_secondary_text_color": "var(--text-primary)",
        "button_secondary_border_color": "var(--border)",
        "checkbox_background_color_selected": "var(--accent)",
        "checkbox_border_color_selected": "var(--accent)",
        "checkbox_border_color_focus": "var(--accent)",
        "slider_color": "var(--accent)",
        "code_background_fill": "var(--bg-sidebar)",
        "link_text_color": "var(--accent)",
        "link_text_color_hover": "var(--accent-hover)",
    }
    return theme.set(
        **tokens,
        **{f"{name}_dark": value for name, value in tokens.items()},
        block_shadow="none",
        block_shadow_dark="none",
        block_border_width="1px",
    )
