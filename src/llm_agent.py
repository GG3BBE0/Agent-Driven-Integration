"""
PromptForge — the LLM "Prompt-Engineer Agent".

Takes a user's casual idea (in any language) and rewrites it into a structured,
optimized prompt for Stable Diffusion XL. The agent is responsible for:

  * expanding a terse idea into a vivid, concrete scene description,
  * adding photographic / artistic quality modifiers appropriate to the style,
  * producing a matching negative prompt,
  * recommending sampling parameters (steps / guidance / aspect ratio).

Two interchangeable backends are supported (selected in config.py):
  * "local"  -> a Hugging Face instruct model run in-process (default, offline)
  * "openai" -> any OpenAI-compatible chat endpoint (Ollama / OpenRouter / NIM /
                OpenCode Big Pickle).

The agent is prompted to answer in strict JSON; `_extract_json` makes parsing
robust to the usual LLM quirks (code fences, leading prose, trailing commas).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from typing import Optional

from . import config

# ---------------------------------------------------------------------------
# Prompt engineering: the system prompt that defines the agent's behaviour
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are PromptForge, an expert prompt engineer for the Stable \
Diffusion XL text-to-image model. Your job is to transform a user's rough idea \
(which may be in any language) into a single, highly effective English prompt.

Follow these rules:
1. Expand vague ideas into a concrete, visual scene: name the subject, setting, \
   lighting, mood, color palette, camera/lens or art medium, and composition.
2. Use comma-separated descriptive tags and short phrases — the style SDXL \
   responds to best. Front-load the most important concepts.
3. Add 3-6 quality boosters that fit the requested style (e.g. "cinematic \
   lighting, ultra detailed, 8k, sharp focus" for photoreal; "masterpiece, \
   intricate linework, vibrant colors" for illustration).
4. Write a negative prompt listing what to avoid (artifacts, bad anatomy, \
   watermark, lowres, etc.), tuned to the style.
5. Recommend sampling parameters that suit the requested style.

Respond with ONLY a JSON object, no prose, no code fences, in exactly this schema:
{
  "prompt": "<the optimized positive prompt>",
  "negative_prompt": "<the negative prompt>",
  "style": "<one short label for the chosen visual style>",
  "steps": <integer 20-50>,
  "guidance_scale": <float 4.0-9.0>,
  "aspect_ratio": "<one of: 1:1, 3:2, 2:3, 16:9, 9:16>",
  "rationale": "<one sentence on the creative choices made>"
}"""

USER_TEMPLATE = """User idea: {idea}
Desired style: {style}
Extra instructions: {extra}

Produce the JSON now."""

# Aspect ratio -> (width, height) at SDXL's native ~1MP resolution.
ASPECT_TO_WH = {
    "1:1": (1024, 1024),
    "3:2": (1216, 832),
    "2:3": (832, 1216),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
}


@dataclass
class ForgedPrompt:
    prompt: str
    negative_prompt: str
    style: str
    steps: int
    guidance_scale: float
    aspect_ratio: str
    rationale: str

    @property
    def width(self) -> int:
        return ASPECT_TO_WH.get(self.aspect_ratio, (1024, 1024))[0]

    @property
    def height(self) -> int:
        return ASPECT_TO_WH.get(self.aspect_ratio, (1024, 1024))[1]

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Robust JSON extraction
# ---------------------------------------------------------------------------
def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM response, tolerating fences/prose."""
    text = text.strip()
    # strip ```json ... ``` fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        # otherwise grab from the first { to the last }
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    # remove trailing commas that break json.loads
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return json.loads(text)


_FALLBACK_NEG = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, "
    "fewer digits, cropped, worst quality, low quality, jpeg artifacts, signature, "
    "watermark, username, blurry, deformed, ugly"
)


def _coerce(data: dict, idea: str) -> ForgedPrompt:
    """Validate / clamp the model's JSON into a ForgedPrompt with safe defaults."""
    def clampf(v, lo, hi, d):
        try:
            return max(lo, min(hi, float(v)))
        except (TypeError, ValueError):
            return d

    def clampi(v, lo, hi, d):
        try:
            return max(lo, min(hi, int(v)))
        except (TypeError, ValueError):
            return d

    ar = str(data.get("aspect_ratio", "1:1")).strip()
    if ar not in ASPECT_TO_WH:
        ar = "1:1"
    return ForgedPrompt(
        prompt=str(data.get("prompt") or idea).strip(),
        negative_prompt=str(data.get("negative_prompt") or _FALLBACK_NEG).strip(),
        style=str(data.get("style") or "default").strip(),
        steps=clampi(data.get("steps"), 20, 50, config.DEFAULT_STEPS),
        guidance_scale=clampf(data.get("guidance_scale"), 4.0, 9.0, config.DEFAULT_GUIDANCE),
        aspect_ratio=ar,
        rationale=str(data.get("rationale") or "").strip(),
    )


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class _LocalLLM:
    """Hugging Face instruct model loaded once and reused (offline-friendly)."""

    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = getattr(torch, config.LLM_DTYPE, torch.bfloat16)
        print(f"[llm_agent] loading {config.LOCAL_LLM_MODEL} on {config.LLM_DEVICE} ...")
        self.tok = AutoTokenizer.from_pretrained(config.LOCAL_LLM_MODEL)
        # transformers >=4.56 / 5.x renamed `torch_dtype` -> `dtype`; support both.
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                config.LOCAL_LLM_MODEL, dtype=dtype
            ).to(config.LLM_DEVICE)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                config.LOCAL_LLM_MODEL, torch_dtype=dtype
            ).to(config.LLM_DEVICE)
        self.model.eval()
        self.device = config.LLM_DEVICE

    def chat(self, system: str, user: str) -> str:
        import torch

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tok([text], return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tok.eos_token_id,
            )
        gen = out[0][inputs.input_ids.shape[1] :]
        return self.tok.decode(gen, skip_special_tokens=True)


class _OpenAILLM:
    """Any OpenAI-compatible endpoint (Ollama / OpenRouter / NIM / Big Pickle)."""

    def __init__(self) -> None:
        from openai import OpenAI

        self.client = OpenAI(
            base_url=config.OPENAI_BASE_URL, api_key=config.OPENAI_API_KEY
        )
        self.model = config.OPENAI_MODEL

    def chat(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.7,
        )
        return resp.choices[0].message.content


class PromptEngineerAgent:
    """High-level agent: idea -> ForgedPrompt. Lazily loads its backend."""

    def __init__(self) -> None:
        self._backend = None

    def _ensure(self):
        if self._backend is None:
            if config.LLM_BACKEND == "openai":
                self._backend = _OpenAILLM()
            else:
                self._backend = _LocalLLM()
        return self._backend

    def forge(
        self, idea: str, style: str = "auto", extra: str = ""
    ) -> ForgedPrompt:
        backend = self._ensure()
        user = USER_TEMPLATE.format(
            idea=idea.strip() or "a beautiful landscape",
            style=style or "auto",
            extra=extra or "(none)",
        )
        raw = backend.chat(SYSTEM_PROMPT, user)
        try:
            data = _extract_json(raw)
        except (json.JSONDecodeError, ValueError):
            # Last-resort fallback: use the raw idea as the prompt so the app
            # still produces an image even if the LLM misbehaves.
            data = {"prompt": idea, "style": style}
        return _coerce(data, idea)


# module-level singleton (created on first use)
_AGENT: Optional[PromptEngineerAgent] = None


def get_agent() -> PromptEngineerAgent:
    global _AGENT
    if _AGENT is None:
        _AGENT = PromptEngineerAgent()
    return _AGENT
