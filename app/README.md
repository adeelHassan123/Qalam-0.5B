# Qalam-0.5B Interactive Bilingual Demo (`app/`)

Modular Gradio web application for **Qalam-0.5B** (`furqanahmadbasra/qalam-0.5b-sft`), supporting real-time streaming Urdu–English chat, live side-by-side model comparison (`Qalam-0.5B` vs. `Qwen2.5-0.5B-Instruct` / `Direct SFT` / `Base`), and verified Stage 2–4 evaluation tables.

## Folder Structure

```text
app/
├── demo.py                  # Main entrypoint (python -m app.demo)
├── config.py                # Model registry, curated bilingual prompts & chart path
├── inference.py             # Thread-safe lazy ModelManager (_load_lock) + TextIteratorStreamer
├── remote.py                # Streaming Hugging Face Endpoint and Colab bridge inference
├── download_models.py       # Offline model downloader (downloads/models/)
├── theme.py                 # Bridges Gradio components to the shared theme tokens
├── styles.css               # Warm beige parchment & forest-emerald tokens, Urdu RTL typography, responsive layouts
└── tabs/
    ├── chat_tab.py          # Tab 1: Streaming Urdu/English chat + controls + live telemetry
    ├── compare_tab.py       # Tab 2: Concurrent side-by-side comparison on identical prompts
    ├── benchmark_tab.py     # Tab 3: Verified Perplexity, Stage 4 LLM-as-a-Judge & tasks.png
    └── download_tab.py      # Tab 4: One-click offline model downloader & saved paths
```

## Run Locally

```bash
python -m app.demo --port 7860
```
Optional flags:
- `--port 7860` — custom port
- `--share` — create a public Gradio share link
- `--preload` — pre-load `furqanahmadbasra/qalam-0.5b-sft` before opening the UI
- `--model-path <local_or_hf_path>` — override the default `Qalam-0.5B` checkpoint

The interface lives in `app/`. The Colab notebook and Space deployment script both
launch the same app through `app.demo.build_app`.

In Chat and Compare, press **Enter** to submit or **Shift+Enter** to insert a line break.
Use **Download models** below **Evaluation** in the local app to save model files and
see their paths. The same downloader runs with `python -m app.download_models instruct`.

## Choose where the model runs

Use **Inference** in the left sidebar to set the default. In **Compare → Settings**,
use **Run Model A on** and **Run Model B on** to override it for either model.
Each reply streams as soon as its model is ready.

**Local** is the default. The app uses the CPU or GPU on the machine running it.
The app checks `downloads/models/` and the Hugging Face cache before fetching a model.

**Hugging Face** sends the prompt, system prompt, and any chat history to a hosted chat service.
It needs an inference-enabled token. The published Qalam repositories currently have no
Inference Provider listed, so use a dedicated [Hugging Face Inference Endpoint](https://huggingface.co/docs/inference-endpoints/index)
deployed with the Qalam checkpoint and a chat-compatible engine. In PowerShell:

```powershell
$env:HF_TOKEN = "hf_..."
$env:QALAM_HF_ENDPOINT = "https://YOUR-ENDPOINT.endpoints.huggingface.cloud"
python -m app.demo
```

For comparison models with dedicated endpoints, set `QALAM_HF_ENDPOINT_DIRECT_SFT`,
`QALAM_HF_ENDPOINT_INSTRUCT`, or `QALAM_HF_ENDPOINT_BASE` as needed. Models with
a compatible Inference Provider can use their repository ID directly. When using a
billing-enabled token, keep the app private or restrict access to authorized users.

**Colab** appears if you set `QALAM_COLAB_URL`. Run the
[`05_live_demo_colab.ipynb` notebook](../notebooks/05_live_demo_colab.ipynb) and copy the
live Gradio share URL. Keep the notebook running while you use the app.

```powershell
$env:QALAM_COLAB_URL = "https://YOUR-DEMO.gradio.live"
python -m app.demo
```
