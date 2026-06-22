"""
Headless smoke test for the full pipeline (no Gradio / browser needed).

Runs the LLM prompt-engineer agent on a sample idea, then renders one image
with SDXL and saves it to outputs/. Use this to verify the backends work and
to generate demo screenshots.

    python -m src.test_pipeline "a cat astronaut floating in a neon nebula"
"""
from __future__ import annotations

import sys
import time

from .llm_agent import get_agent
from .diffusion_backend import get_backend


def main():
    idea = sys.argv[1] if len(sys.argv) > 1 else "a cat astronaut floating in a neon nebula"
    style = sys.argv[2] if len(sys.argv) > 2 else "cinematic film still"

    print(f"\n=== Stage 1: Prompt-Engineer Agent ===\nidea: {idea!r}  style: {style!r}")
    t0 = time.time()
    fp = get_agent().forge(idea, style)
    print(f"[{time.time()-t0:.1f}s] forged prompt:")
    for k, v in fp.to_dict().items():
        print(f"  {k:15s}: {v}")

    print(f"\n=== Stage 2: SDXL render ({fp.width}x{fp.height}) ===")
    t0 = time.time()
    image, seed = get_backend().generate(
        prompt=fp.prompt,
        negative_prompt=fp.negative_prompt,
        steps=fp.steps,
        guidance_scale=fp.guidance_scale,
        width=fp.width,
        height=fp.height,
        seed=42,
    )
    path = get_backend().save(image, tag="smoketest")
    print(f"[{time.time()-t0:.1f}s] saved -> {path}  (seed={seed})")
    print("\nOK: full pipeline works.")


if __name__ == "__main__":
    main()
