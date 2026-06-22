#!/usr/bin/env bash
# Launch PromptForge Studio.
#
# Usage:
#   ./run.sh              # local LLM (Qwen2.5) on cuda:1 + SDXL on cuda:2
#   PF_LLM_BACKEND=openai ./run.sh   # use an OpenAI-compatible endpoint instead
#
# Override any knob from src/config.py via PF_* environment variables.
set -e
cd "$(dirname "$0")"

# Pin the two free GPUs (indices 1 and 2 on this box). The code addresses them
# as cuda:1 / cuda:2 via PF_LLM_DEVICE / PF_SD_DEVICE; we keep all GPUs visible
# so those absolute indices resolve correctly.
export PF_LLM_DEVICE="${PF_LLM_DEVICE:-cuda:1}"
export PF_SD_DEVICE="${PF_SD_DEVICE:-cuda:2}"

# Activate the conda env if available, otherwise assume deps are on PATH.
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate hw7 2>/dev/null || true
fi

exec python -m src.app
