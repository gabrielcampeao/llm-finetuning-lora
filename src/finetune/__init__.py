"""LLM fine-tuning pipeline with LoRA/QLoRA."""

import os

__version__ = "0.7.0"

# Recent transformers versions download faster layers from the Hub and run them by default.
# The one for Qwen3.5 needs triton, so training stopped on Windows. Set it to YES to opt in.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
