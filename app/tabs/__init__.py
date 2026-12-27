"""Modular UI tabs for Qalam-0.5B."""
"""Gradio views for the Qalam workspace."""

import gradio as gr


def bind_settings_toggle(button: gr.Button, drawer: gr.Column) -> None:
    opened = gr.State(False)

    def toggle(is_open: bool):
        visible = not is_open
        return visible, gr.update(visible=visible), "Hide settings" if visible else "Settings"

    button.click(toggle, opened, [opened, drawer, button], queue=False, api_name=False)
