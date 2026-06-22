# Agent Collaboration Log — PromptForge Studio

This log documents the agent-driven development of **PromptForge Studio**,
following the four-phase workflow required by the assignment. It records the
key prompts, the tools used, and the technical bottlenecks resolved with the
agent's help.

* **Agent / CLI tool:** Claude Code (Anthropic `claude-opus-4-8`), terminal agent
* **Role split:** the developer acted as *architect / system planner*; the agent
  performed environment discovery, code generation, and debugging.
* **Compute:** local workstation, 7× RTX 3090 (GPUs 1 & 2 reserved for this app).

---

## Phase 1 — Ideation and Planning

**Goal:** pick a project that uses *both* required technology families (LLM +
Diffusion) and is realistic to build and demo locally.

**Key prompt (developer → agent):**
> "Build the HW7 capstone. It must combine an LLM and a Diffusion/Flow-Matching
> model into an interactive app with a UI. You can use GPU 1 and 2."

**Agent actions & decisions:**
* Probed the environment before proposing anything (see Phase 2) instead of
  assuming a stack.
* Proposed **PromptForge Studio**: an LLM *prompt-engineer agent* that converts
  a casual idea into an optimized SDXL prompt, then SDXL renders it. Rationale:
  it gives each model a job it is genuinely good at, and the LLM↔diffusion
  hand-off is a clean, gradable architecture.

**Outcome:** objective = "agentic text-to-image studio"; core features =
(1) multilingual idea → structured prompt, (2) txt2img + img2img, (3) editable
prompt & reproducible seeds; stack = Qwen2.5 + SDXL + Gradio.

---

## Phase 2 — Architecture Design and Task Decomposition

**Goal:** turn the idea into concrete tasks and fix the integration contract.

**Environment discovery (agent ran these to ground the design):**
```bash
nvidia-smi --query-gpu=... --format=csv      # found 7× RTX 3090, GPUs 1,2 free
conda env list                               # found umamba (torch+cu, working CUDA)
python - <<'PY' ... urllib.request ...       # HF + PyPI reachable; OpenRouter/opencode 403 (no key)
```

**Bottleneck #1 — no API keys, no Ollama, no `curl`.**
Resolution: the agent verified Hugging Face + PyPI were reachable and a HF token
was present, then chose a **fully local** default (Qwen2.5 + SDXL) while keeping
an **OpenAI-compatible backend** as a configuration option, so the graded app
runs offline but can still be pointed at Big Pickle / OpenRouter / NIM later.

**Task decomposition produced:**
1. `config.py` — env-var driven settings (local ↔ API switch).
2. `llm_agent.py` — the Prompt-Engineer Agent + robust JSON parsing.
3. `diffusion_backend.py` — SDXL txt2img/img2img with shared weights.
4. `app.py` — Gradio two-stage UI.
5. `test_pipeline.py` — headless smoke test for verification/screenshots.
6. Docs: `README.md`, this log, `requirements.txt`, `run.sh`.

**Integration contract (frozen here):** Stage 1 returns a strict JSON object
(`prompt`, `negative_prompt`, `style`, `steps`, `guidance_scale`,
`aspect_ratio`, `rationale`) validated into a `ForgedPrompt` dataclass. This
decouples the two models — either side can be swapped without touching the other.

---

## Phase 3 — Code Generation and Implementation

**Goal:** implement the core logic with precise, version-aware context.

**Key prompts (developer → agent):**
> "LLM backend must be swappable: local `transformers` *or* any OpenAI-compatible
> endpoint. The agent must emit strict JSON and you must parse it defensively."

> "SDXL must support both txt2img and img2img while sharing weights so both fit
> on one 24 GB card."

**Bottleneck #2 — environment build without disturbing existing envs.**
The box already had carefully-pinned conda envs (`umamba`, `plant`, ...). The
agent cloned the working CUDA env (`conda create -n hw7 --clone umamba`) and
`pip`-installed only the additive pure-Python libs (`diffusers`, `gradio`,
`accelerate`, upgraded `transformers`) — reusing a known-good PyTorch/CUDA build
instead of risking a fresh torch install.

**Bottleneck #3 — LLMs don't reliably emit clean JSON.**
The agent implemented `_extract_json` (strips ```code fences```, slices first
`{` … last `}`, removes trailing commas) plus a `_coerce` layer that clamps
`steps`/`guidance`/`aspect_ratio` to valid ranges and falls back to using the
raw idea as the prompt — so the app *always* produces an image even if the model
misbehaves.

**Bottleneck #4 — VRAM for two pipelines.**
img2img is constructed from the txt2img pipeline's `.components`, so the second
mode adds **zero** extra weight memory.

**Verification (agent ran the pipeline headless before building the UI):**
```
$ python -m src.test_pipeline "a cat astronaut floating in a neon nebula" "cinematic film still"
=== Stage 1: Prompt-Engineer Agent ===   [83.3s]  -> structured JSON prompt produced
=== Stage 2: SDXL render (1344x768) ===  [92.2s]  -> outputs/smoketest_0001.png  (seed=42)
OK: full pipeline works.
```
The agent also discovered a real-world quirk here: SDXL's CLIP text encoder
truncates prompts beyond 77 tokens, so the system prompt was tuned to favour
front-loaded, concise tag-style prompts.

---

## Phase 4 — Interface Encapsulation and Finalization

**Goal:** wrap the backends in an interactive app and write the docs.

**Key prompt (developer → agent):**
> "Generate a Gradio UI: left column = idea → forged prompt (editable); right
> column = render settings + output. One button forges, one generates. Include
> multilingual examples and an img2img accordion."

**Agent actions:**
* Built `app.py` with `gr.Blocks` (Soft theme), a two-column layout, an
  `img2img` accordion, multilingual `gr.Examples`, and seed feedback for
  reproducibility.
* Wrote `README.md` (architecture diagram, data-exchange schema, local-run
  instructions), `requirements.txt`, `run.sh`, and `.env.example`.

---

## Tooling summary

| Tool | Used for |
|------|----------|
| Claude Code (claude-opus-4-8) | full-lifecycle agent: discovery, codegen, debugging, docs |
| `conda` / `pip` | cloned a CUDA env (`hw7`) and added diffusers/gradio |
| 🤗 `transformers` | local Qwen2.5-3B-Instruct prompt-engineer agent |
| 🤗 `diffusers` | Stable Diffusion XL txt2img / img2img |
| Gradio 4 | interactive UI |
| Hugging Face Hub | model weights (Qwen2.5, SDXL) |

## Reproducibility notes
* GPUs pinned via `PF_LLM_DEVICE=cuda:1`, `PF_SD_DEVICE=cuda:2`.
* Image generation takes an explicit seed; the UI echoes the used seed so any
  result can be regenerated exactly.
