"""
PromptForge — the Diffusion backend (Stable Diffusion XL via 🤗 diffusers).

Wraps SDXL for two modes:
  * txt2img : generate from the forged prompt alone,
  * img2img : transform an uploaded image guided by the forged prompt.

The two pipelines share the same UNet/VAE/text-encoder weights (only ~7 GB VRAM
total) so both modes fit comfortably on a single RTX 3090.
"""
from __future__ import annotations

import os
from typing import Optional

from . import config


class DiffusionBackend:
    def __init__(self) -> None:
        self._txt2img = None
        self._img2img = None
        self._device = config.SD_DEVICE

    # -- lazy loading so the UI can start before weights are resident ----------
    def _load(self):
        if self._txt2img is not None:
            return
        import torch
        from diffusers import (
            StableDiffusionXLImg2ImgPipeline,
            StableDiffusionXLPipeline,
        )

        dtype = getattr(torch, config.SD_DTYPE, torch.float16)
        print(f"[diffusion] loading {config.SD_MODEL} on {self._device} ...")
        self._txt2img = StableDiffusionXLPipeline.from_pretrained(
            config.SD_MODEL,
            torch_dtype=dtype,
            use_safetensors=True,
            variant="fp16" if config.SD_DTYPE == "float16" else None,
        ).to(self._device)
        # reuse components -> img2img costs no extra VRAM
        self._img2img = StableDiffusionXLImg2ImgPipeline(**self._txt2img.components).to(
            self._device
        )
        # memory-efficient attention if available
        try:
            self._txt2img.enable_xformers_memory_efficient_attention()
            self._img2img.enable_xformers_memory_efficient_attention()
        except Exception:
            pass
        print("[diffusion] ready.")

    def _seed(self, seed: Optional[int]):
        import torch

        g = torch.Generator(device=self._device)
        if seed is None or int(seed) < 0:
            seed = torch.seed() % (2**31)
        g.manual_seed(int(seed))
        return g, int(seed)

    # -- public API ------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        steps: int = config.DEFAULT_STEPS,
        guidance_scale: float = config.DEFAULT_GUIDANCE,
        width: int = config.DEFAULT_WIDTH,
        height: int = config.DEFAULT_HEIGHT,
        seed: Optional[int] = None,
        init_image=None,
        strength: float = 0.6,
    ):
        """Run txt2img (init_image=None) or img2img. Returns (PIL.Image, used_seed)."""
        self._load()
        generator, used_seed = self._seed(seed)

        if init_image is not None:
            image = self._img2img(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=init_image.convert("RGB"),
                strength=float(strength),
                num_inference_steps=int(steps),
                guidance_scale=float(guidance_scale),
                generator=generator,
            ).images[0]
        else:
            image = self._txt2img(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=int(steps),
                guidance_scale=float(guidance_scale),
                width=int(width),
                height=int(height),
                generator=generator,
            ).images[0]
        return image, used_seed

    def save(self, image, tag: str = "img") -> str:
        """Persist an image to the outputs dir; returns the file path."""
        existing = len(os.listdir(config.OUTPUT_DIR))
        path = os.path.join(config.OUTPUT_DIR, f"{tag}_{existing:04d}.png")
        image.save(path)
        return path


_BACKEND: Optional[DiffusionBackend] = None


def get_backend() -> DiffusionBackend:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = DiffusionBackend()
    return _BACKEND
