# 🔨 PromptForge Studio

**An Agentic Text-to-Image Generation Studio**
*Capstone project — "Deep Generative Models" (HW7: Agent-Driven Integration Project)*

PromptForge Studio combines a **Large Language Model** and a **Diffusion Model**
into a single interactive app. You type a rough idea in *any language*; an LLM
**prompt-engineer agent** rewrites it into a structured, optimized Stable
Diffusion XL prompt; then **SDXL** renders the image. The whole pipeline runs
locally on two GPUs, and the LLM backend is swappable to any OpenAI-compatible
service (Ollama, OpenRouter, NVIDIA NIM, OpenCode *Big Pickle*).

---

## 1. Why this project

The assignment asks for a generative-AI app that applies **LLMs** *and/or*
**Diffusion / Flow-Matching** models and is built through an agentic workflow.
PromptForge deliberately uses **both** required technology families and wires
them together so each does what it is best at:

| Stage | Technology | Role |
|-------|-----------|------|
| **1 — Forge** | LLM (Qwen2.5-3B-Instruct) | Prompt engineering: idea → optimized SDXL prompt, negative prompt, and sampling parameters, emitted as strict JSON. |
| **2 — Render** | Diffusion (Stable Diffusion XL) | txt2img / img2img generation from the (editable) forged prompt. |
| **UI** | Gradio | Two-stage interactive studio with live editing and reproducible seeds. |

The interesting idea: an LLM is a far better *prompt engineer* than most users,
so we let it bridge plain natural language and the "tag-soup" prompt dialect
that diffusion models respond to best.

---

## 2. System architecture

```
                ┌──────────────────────────────────────────────────────────┐
                │                    Gradio UI  (src/app.py)                 │
                │   idea + style ──►            ◄── editable prompt/params   │
                └───────┬───────────────────────────────────┬───────────────┘
                        │ Stage 1                            │ Stage 2
                        ▼                                    ▼
        ┌───────────────────────────────┐     ┌──────────────────────────────┐
        │  Prompt-Engineer Agent (LLM)  │     │   Diffusion Backend (SDXL)    │
        │  src/llm_agent.py             │     │   src/diffusion_backend.py    │
        │                               │     │                               │
        │  • system prompt (role)       │     │  • SDXL txt2img pipeline      │
        │  • JSON-structured output     │     │  • SDXL img2img pipeline      │
        │  • robust JSON extraction     │     │    (shared weights)           │
        │                               │     │  • seed control / save        │
        │  backend = local  | openai    │     │                               │
        └───────────────┬───────────────┘     └───────────────┬──────────────┘
                        │                                      │
              cuda:1  Qwen2.5-3B                       cuda:2  SDXL base 1.0
```

### Data exchange format (Stage 1 → Stage 2)

The agent returns a strict JSON object; the app validates/clamps it into a
`ForgedPrompt` dataclass:

```json
{
  "prompt": "a cat astronaut floating in a neon nebula, cinematic film still, ...",
  "negative_prompt": "lowres, bad anatomy, watermark, ...",
  "style": "cinematic film still",
  "steps": 30,
  "guidance_scale": 6.5,
  "aspect_ratio": "16:9",
  "rationale": "Chose cinematic lighting and a wide aspect to emphasize scale."
}
```

This contract is what lets the two models stay decoupled: swapping the LLM
backend or the diffusion checkpoint requires no change to the other side.

---

## 3. Repository layout

```
promptforge-studio/
├── src/
│   ├── config.py             # all settings via PF_* env vars (local or API)
│   ├── llm_agent.py          # Prompt-Engineer Agent (local HF + OpenAI-compatible)
│   ├── diffusion_backend.py  # SDXL txt2img + img2img
│   ├── app.py                # Gradio UI (entry point)
│   └── test_pipeline.py      # headless smoke test (no browser)
├── outputs/                  # generated images land here
├── requirements.txt
├── run.sh                    # convenience launcher
├── .env.example              # configuration template
└── README.md
```

---

## 4. Local execution

### 4.1 Requirements
* NVIDIA GPU(s) with ≥ 12 GB VRAM (project was developed on 2× RTX 3090).
* CUDA 12.x, Python 3.10, ~15 GB free disk for model weights.

### 4.2 Install

```bash
# 1. create an environment with a CUDA-matched PyTorch
conda create -n hw7 python=3.10 -y && conda activate hw7
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. install the project deps
cd promptforge-studio
pip install -r requirements.txt
```

The first run downloads `Qwen/Qwen2.5-3B-Instruct` (~6 GB) and
`stabilityai/stable-diffusion-xl-base-1.0` (~7 GB) from Hugging Face.

### 4.3 Run

```bash
./run.sh
# then open http://localhost:7860
```

By default the LLM runs on **cuda:1** and SDXL on **cuda:2**. Change the GPUs or
any other knob with environment variables (see `.env.example`), e.g.:

```bash
PF_LLM_DEVICE=cuda:0 PF_SD_DEVICE=cuda:0 ./run.sh
```

### 4.4 Use a remote / API LLM instead of the local one

Set `PF_LLM_BACKEND=openai` and point it at any OpenAI-compatible endpoint:

```bash
# Ollama (local quantized model)
PF_LLM_BACKEND=openai PF_OPENAI_BASE_URL=http://localhost:11434/v1 \
PF_OPENAI_MODEL=qwen2.5:3b ./run.sh

# OpenRouter / NVIDIA NIM / OpenCode Big Pickle — same pattern, set URL+model+key
```

### 4.5 Headless verification (no UI)

```bash
python -m src.test_pipeline "a lighthouse on a stormy cliff at dawn" "cinematic film still"
# prints the forged prompt and saves outputs/smoketest_XXXX.png
```

---

## 5. Demo

The full pipeline runs end-to-end on the local 2× RTX 3090 setup. (LLM forge
≈ a few seconds; SDXL render ≈ 90 s for 30–40 steps.)

| | |
|---|---|
| Two-stage UI with a completed generation | `assets/ui_demo_result.png` |
| Empty landing page | `assets/ui_landing.png` |
| Sample output — photoreal snow leopard | `assets/sample_snow_leopard.png` |
| Sample output — cinematic cat astronaut | `assets/sample_cat_astronaut.png` |

Example: typing *"a majestic snow leopard on a misty himalayan ridge at sunrise"*
→ the agent forges a full SDXL prompt (subject, lighting, lens, quality tags),
a matching negative prompt, and recommends `style=photoreal, aspect 2:3,
steps 30, guidance 7.5` → SDXL renders the portrait shown above.

---

## 6. Tech stack

* **LLM:** Qwen2.5-3B-Instruct via 🤗 `transformers` (swappable → OpenAI API)
* **Diffusion:** Stable Diffusion XL base 1.0 via 🤗 `diffusers`
* **UI:** Gradio 4
* **Runtime:** PyTorch + CUDA 12, 2× NVIDIA RTX 3090

---

## 7. Deliverables map (for grading)

| Required deliverable | Location |
|----------------------|----------|
| Source code | `src/` |
| Dependency list | `requirements.txt` |
| Project documentation | this `README.md` |
| Agent collaboration log | `../WORKFLOW_LOG.md` |
| Demonstration materials | `../assets/` (screenshots / video) |

---

## 8. License / attribution

Built for educational use. Model weights are governed by their respective
licenses (Qwen2.5 — Apache-2.0; SDXL — CreativeML OpenRAIL++-M).
