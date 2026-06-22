"""
PromptForge Studio — Gradio app.

A two-stage agentic text-to-image studio:

  Stage 1  (LLM)        an idea in any language  ->  a structured, optimized
                        SDXL prompt + negative prompt + suggested parameters.
  Stage 2  (Diffusion)  the (editable) prompt    ->  a generated image,
                        via SDXL txt2img or img2img.

Run:  python -m src.app      (from the project root)
"""
from __future__ import annotations

import gradio as gr

from . import config
from .llm_agent import ASPECT_TO_WH, get_agent
from .diffusion_backend import get_backend

STYLE_CHOICES = [
    "auto",
    "photorealistic",
    "cinematic film still",
    "digital illustration",
    "anime",
    "oil painting",
    "watercolor",
    "3D render",
    "pixel art",
    "line art sketch",
]


# ---------------------------------------------------------------------------
# Stage 1 — the Prompt-Engineer Agent
# ---------------------------------------------------------------------------
def forge_prompt(idea: str, style: str, extra: str):
    if not idea or not idea.strip():
        raise gr.Error("Please enter an idea first.")
    fp = get_agent().forge(idea, style, extra)
    w, h = ASPECT_TO_WH.get(fp.aspect_ratio, (1024, 1024))
    info = (
        f"**Style:** {fp.style}  |  **Aspect:** {fp.aspect_ratio} ({w}×{h})  |  "
        f"**Steps:** {fp.steps}  |  **Guidance:** {fp.guidance_scale}\n\n"
        f"*{fp.rationale}*"
    )
    return fp.prompt, fp.negative_prompt, fp.steps, fp.guidance_scale, fp.aspect_ratio, info


# ---------------------------------------------------------------------------
# Stage 2 — the Diffusion backend
# ---------------------------------------------------------------------------
def generate_image(
    prompt, negative_prompt, steps, guidance, aspect, seed, init_image, strength
):
    if not prompt or not prompt.strip():
        raise gr.Error("No prompt to render — run 'Forge prompt' or type one in.")
    w, h = ASPECT_TO_WH.get(aspect, (1024, 1024))
    backend = get_backend()
    image, used_seed = backend.generate(
        prompt=prompt,
        negative_prompt=negative_prompt,
        steps=int(steps),
        guidance_scale=float(guidance),
        width=w,
        height=h,
        seed=int(seed),
        init_image=init_image,
        strength=float(strength),
    )
    backend.save(image, tag="img2img" if init_image is not None else "txt2img")
    return image, f"Done. Seed used: **{used_seed}** — reuse it to reproduce this image."


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def build_ui():
    with gr.Blocks(title="PromptForge Studio", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🔨 PromptForge Studio\n"
            "**Agentic text-to-image studio** — an LLM prompt-engineer agent turns "
            "your rough idea into an optimized prompt, then Stable Diffusion XL "
            "renders it. *(Deep Generative Models — HW7)*"
        )

        with gr.Row():
            # ----- left column: idea + forged prompt -----
            with gr.Column(scale=1):
                gr.Markdown("### 1 · Describe your idea")
                idea = gr.Textbox(
                    label="Your idea (any language)",
                    placeholder="一隻太空人貓咪漂浮在霓虹星雲裡 / a cat astronaut in a neon nebula",
                    lines=3,
                )
                with gr.Row():
                    style = gr.Dropdown(
                        STYLE_CHOICES, value="auto", label="Style"
                    )
                extra = gr.Textbox(
                    label="Extra instructions (optional)",
                    placeholder="e.g. cold color palette, close-up, dramatic shadows",
                    lines=1,
                )
                forge_btn = gr.Button("✨ Forge prompt", variant="primary")

                gr.Markdown("### 2 · Review / edit the forged prompt")
                prompt = gr.Textbox(label="Positive prompt", lines=4)
                negative_prompt = gr.Textbox(label="Negative prompt", lines=2)
                forge_info = gr.Markdown()

            # ----- right column: params + output -----
            with gr.Column(scale=1):
                gr.Markdown("### 3 · Render settings")
                with gr.Row():
                    steps = gr.Slider(20, 50, value=config.DEFAULT_STEPS, step=1, label="Steps")
                    guidance = gr.Slider(4.0, 9.0, value=config.DEFAULT_GUIDANCE, step=0.1, label="Guidance (CFG)")
                with gr.Row():
                    aspect = gr.Dropdown(list(ASPECT_TO_WH.keys()), value="1:1", label="Aspect ratio")
                    seed = gr.Number(value=-1, label="Seed (-1 = random)", precision=0)

                with gr.Accordion("img2img (optional)", open=False):
                    init_image = gr.Image(label="Init image", type="pil", height=200)
                    strength = gr.Slider(
                        0.2, 0.9, value=0.6, step=0.05,
                        label="Strength (higher = more change)",
                    )

                generate_btn = gr.Button("🎨 Generate image", variant="primary")
                output = gr.Image(label="Result", height=460)
                gen_info = gr.Markdown()

        # ----- wiring -----
        forge_btn.click(
            forge_prompt,
            inputs=[idea, style, extra],
            outputs=[prompt, negative_prompt, steps, guidance, aspect, forge_info],
        )
        generate_btn.click(
            generate_image,
            inputs=[prompt, negative_prompt, steps, guidance, aspect, seed, init_image, strength],
            outputs=[output, gen_info],
        )

        gr.Examples(
            examples=[
                ["a lighthouse on a stormy cliff at dawn", "cinematic film still", ""],
                ["賽博龐克風格的台北夜市", "photorealistic", "rainy, neon reflections"],
                ["a cozy reading nook with a sleeping cat", "watercolor", "soft warm light"],
            ],
            inputs=[idea, style, extra],
        )

    return demo


def main():
    demo = build_ui()
    demo.queue().launch(
        server_name=config.SERVER_NAME,
        server_port=config.SERVER_PORT,
        share=False,
    )


if __name__ == "__main__":
    main()
