"""
Central configuration for PromptForge Studio.

All knobs are read from environment variables so the same code runs against a
local Hugging Face model *or* any OpenAI-compatible endpoint (Ollama, OpenRouter,
NVIDIA NIM, OpenCode "Big Pickle", ...). Sensible defaults target the local,
fully self-contained setup used for the homework demo.
"""
from __future__ import annotations

import os


def _get(name: str, default: str) -> str:
    return os.environ.get(name, default)


# ---------------------------------------------------------------------------
# LLM (Prompt-Engineer Agent) backend
# ---------------------------------------------------------------------------
# LLM_BACKEND = "local"  -> run a Hugging Face instruct model in-process
# LLM_BACKEND = "openai" -> call any OpenAI-compatible /chat/completions endpoint
LLM_BACKEND: str = _get("PF_LLM_BACKEND", "local").lower()

# -- local backend --
LOCAL_LLM_MODEL: str = _get("PF_LOCAL_LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
LLM_DEVICE: str = _get("PF_LLM_DEVICE", "cuda:1")
LLM_DTYPE: str = _get("PF_LLM_DTYPE", "bfloat16")

# -- openai-compatible backend (Ollama / OpenRouter / NIM / Big Pickle) --
# Examples:
#   Ollama       : PF_OPENAI_BASE_URL=http://localhost:11434/v1   PF_OPENAI_MODEL=qwen2.5:3b
#   OpenRouter   : PF_OPENAI_BASE_URL=https://openrouter.ai/api/v1 PF_OPENAI_MODEL=anthropic/claude-3.5-sonnet
#   Big Pickle   : PF_OPENAI_BASE_URL=https://opencode.ai/v1       PF_OPENAI_MODEL=opencode/big-pickle
OPENAI_BASE_URL: str = _get("PF_OPENAI_BASE_URL", "http://localhost:11434/v1")
OPENAI_MODEL: str = _get("PF_OPENAI_MODEL", "qwen2.5:3b")
OPENAI_API_KEY: str = _get("PF_OPENAI_API_KEY", "not-needed")

# ---------------------------------------------------------------------------
# Diffusion backend
# ---------------------------------------------------------------------------
SD_MODEL: str = _get("PF_SD_MODEL", "stabilityai/stable-diffusion-xl-base-1.0")
SD_DEVICE: str = _get("PF_SD_DEVICE", "cuda:2")
SD_DTYPE: str = _get("PF_SD_DTYPE", "float16")

# default sampling parameters (overridable from the UI)
DEFAULT_STEPS: int = int(_get("PF_DEFAULT_STEPS", "30"))
DEFAULT_GUIDANCE: float = float(_get("PF_DEFAULT_GUIDANCE", "6.5"))
DEFAULT_WIDTH: int = int(_get("PF_DEFAULT_WIDTH", "1024"))
DEFAULT_HEIGHT: int = int(_get("PF_DEFAULT_HEIGHT", "1024"))

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
OUTPUT_DIR: str = _get(
    "PF_OUTPUT_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"),
)
SERVER_NAME: str = _get("PF_SERVER_NAME", "0.0.0.0")
SERVER_PORT: int = int(_get("PF_SERVER_PORT", "7860"))

os.makedirs(OUTPUT_DIR, exist_ok=True)
