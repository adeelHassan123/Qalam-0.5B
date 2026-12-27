"""Hosted inference for the published models, without loading local weights."""

from __future__ import annotations

import os
import time
from contextlib import closing
from typing import Iterator

from huggingface_hub import InferenceClient, get_token
from huggingface_hub.errors import HfHubHTTPError, OfflineModeIsEnabled

from app.config import MODEL_REGISTRY, ModelSpec

LOCAL = "Local"
HUGGING_FACE = "Hugging Face"
COLAB = "Colab"


def inference_choices() -> list[str]:
    return [LOCAL, HUGGING_FACE, COLAB] if os.getenv("QALAM_COLAB_URL", "").strip() else [LOCAL, HUGGING_FACE]


def _hf_chunks(
    spec: ModelSpec, messages: list[dict[str, str]], max_tokens: int, temperature: float, top_p: float,
) -> Iterator[str]:
    endpoint_var = "QALAM_HF_ENDPOINT" if spec.key == "qalam_sft" else f"QALAM_HF_ENDPOINT_{spec.key.upper()}"
    endpoint = os.getenv(endpoint_var, "").strip()
    token = get_token()
    if not token:
        raise RuntimeError("Set HF_TOKEN on the app server to use Hugging Face inference.")

    try:
        with InferenceClient(model=endpoint or spec.repo_id, token=token, timeout=120) as client:
            for chunk in client.chat_completion(
                messages, max_tokens=max_tokens, stream=True,
                temperature=temperature, top_p=top_p if temperature > 0.01 else 1.0,
            ):
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
    except OfflineModeIsEnabled as exc:
        raise RuntimeError("Hugging Face offline mode is on. Unset HF_HUB_OFFLINE and restart the app.") from exc
    except (StopIteration, ValueError) as exc:
        if endpoint:
            raise RuntimeError(f"Check that {endpoint_var} points to a live chat endpoint for {spec.label}.") from exc
        raise RuntimeError(
            f"No Hugging Face chat provider is available for {spec.label}. "
            f"Deploy the model and set {endpoint_var}, or switch inference mode."
        ) from exc
    except HfHubHTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        guidance = {
            401: "Check HF_TOKEN and its inference permissions.",
            402: "Check the Hugging Face account's inference credits or billing.",
            403: "Check HF_TOKEN permissions for the provider or endpoint.",
            429: "The Hugging Face rate limit was reached. Try again shortly.",
            503: "The Hugging Face endpoint is starting or unavailable. Try again shortly.",
        }
        raise RuntimeError(guidance.get(status, f"Hugging Face rejected the request (HTTP {status}).")) from exc
    except Exception as exc:
        raise RuntimeError("Could not complete the Hugging Face request. Check the endpoint and connection.") from exc


def _colab_replies(
    spec: ModelSpec, messages: list[dict[str, str]], max_tokens: int, temperature: float, top_p: float,
) -> Iterator[str]:
    from gradio_client import Client

    url = os.getenv("QALAM_COLAB_URL", "").strip()
    if not url:
        raise RuntimeError("Set QALAM_COLAB_URL to the live Gradio URL from the Colab notebook.")

    has_system = messages[0]["role"] == "system"
    try:
        with closing(Client(url, verbose=False)) as client:
            job = client.submit(
                user_text=messages[-1]["content"],
                history=messages[1:-1] if has_system else messages[:-1],
                model_name=spec.label,
                sys_text=messages[0]["content"] if has_system else "",
                max_tok=max_tokens,
                temp=temperature,
                p_val=top_p,
                api_name="/respond",
            )
            for history, _, status in job:
                if status.startswith("Error:"):
                    raise RuntimeError(status)
                if history:
                    content = history[-1]["content"]
                    if isinstance(content, str) and content:
                        yield content
            job.result()
    except Exception as exc:
        raise RuntimeError("Colab could not generate a reply. Check that the notebook and its Gradio URL are live.") from exc


def stream_hosted_reply(
    backend: str,
    model_choice: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> Iterator[tuple[str, str]]:
    spec = next((m for m in MODEL_REGISTRY.values() if model_choice in (m.key, m.label, m.repo_id)), None)
    if spec is None:
        raise RuntimeError("Choose a published model for hosted inference.")

    start = time.perf_counter()
    yield "", f"Connecting to {backend}…"
    reply = ""
    if backend == HUGGING_FACE:
        for chunk in _hf_chunks(spec, messages, max_tokens, temperature, top_p):
            reply += chunk
            yield reply, "Generating on Hugging Face…"
    elif backend == COLAB:
        for reply in _colab_replies(spec, messages, max_tokens, temperature, top_p):
            yield reply, "Generating on Colab…"
    else:
        raise RuntimeError("Choose a supported inference mode.")

    if not reply.strip():
        raise RuntimeError(f"{backend} returned an empty reply.")
    yield reply.strip(), f"{spec.repo_id} | {backend} | {time.perf_counter() - start:.1f}s"
