"""Model presets: which LoRA target modules each model family actually needs.

Why this exists: LoRA attaches to layers *by name*, and those names differ between
architectures. Every preset below was checked against the real module tree of the
model (built from its Hugging Face config on the meta device, without downloading
weights). Three examples of what goes wrong without presets:

* **Phi-4 mini** fuses Q, K and V into one ``qkv_proj`` layer. The classic
  ``[q_proj, k_proj, v_proj]`` list matches nothing and training fails.
* **Qwen3.5** is a hybrid model: only 6 of its 24 layers use standard attention
  (``q_proj``); the other 18 use linear attention (``in_proj_qkv``, ``out_proj``).
  The classic list *silently* trains only a quarter of the attention layers.
* **Gemma 4** ships with vision and audio encoders. A regex limits LoRA to the
  ``language_model`` so a text task doesn't touch the other towers.

Run ``python -m finetune.models`` to list the presets.
"""

from __future__ import annotations

from dataclasses import dataclass

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]


@dataclass(frozen=True)
class ModelPreset:
    name: str
    hub_id: str
    family: str
    params_b: float  # parameters in billions, from the Hub safetensors metadata
    license: str
    gated: bool  # True: accept the license on the Hub and log in before downloading
    target_modules: list[str] | str
    max_seq_length: int = 1024
    recommended_4bit: bool = False
    notes: str = ""


PRESETS: dict[str, ModelPreset] = {
    p.name: p
    for p in [
        ModelPreset(
            name="smollm2-135m",
            hub_id="HuggingFaceTB/SmolLM2-135M",
            family="llama",
            params_b=0.13,
            license="apache-2.0",
            gated=False,
            target_modules=ATTENTION,
            max_seq_length=256,
            notes="Tiny; trains on a laptop CPU in about a minute. Used for the charts.",
        ),
        ModelPreset(
            name="qwen3-0.6b",
            hub_id="Qwen/Qwen3-0.6B",
            family="qwen3",
            params_b=0.75,
            license="apache-2.0",
            gated=False,
            target_modules=ATTENTION + MLP,
            notes="Standard attention in every layer. Good CPU or small GPU option.",
        ),
        ModelPreset(
            name="qwen3.5-0.8b",
            hub_id="Qwen/Qwen3.5-0.8B",
            family="qwen3_5",
            params_b=0.87,
            license="apache-2.0",
            gated=False,
            target_modules=ATTENTION + ["in_proj_qkv", "in_proj_z", "out_proj"] + MLP,
            notes="Hybrid: 6 standard attention layers, 18 linear attention layers.",
        ),
        ModelPreset(
            name="qwen3.5-4b",
            hub_id="Qwen/Qwen3.5-4B",
            family="qwen3_5",
            params_b=4.66,
            license="apache-2.0",
            gated=False,
            target_modules=ATTENTION + ["in_proj_qkv", "in_proj_z", "out_proj"] + MLP,
            recommended_4bit=True,
            notes="Same hybrid layout as 0.8B. QLoRA fits in about 8 GB.",
        ),
        ModelPreset(
            name="smollm3-3b",
            hub_id="HuggingFaceTB/SmolLM3-3B",
            family="smollm3",
            params_b=3.08,
            license="apache-2.0",
            gated=False,
            target_modules=ATTENTION + MLP,
            recommended_4bit=True,
            notes="Fully open model (data and training recipe published).",
        ),
        ModelPreset(
            name="phi4-mini",
            hub_id="microsoft/Phi-4-mini-instruct",
            family="phi3",
            params_b=3.84,
            license="mit",
            gated=False,
            target_modules=["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
            recommended_4bit=True,
            notes="Fused qkv_proj and gate_up_proj layers; the classic list fails here.",
        ),
        ModelPreset(
            name="gemma4-e2b",
            hub_id="google/gemma-4-E2B-it",
            family="gemma4",
            params_b=5.12,
            license="apache-2.0",
            gated=False,
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
            recommended_4bit=True,
            notes="Multimodal checkpoint; the regex keeps LoRA off the vision and audio towers.",
        ),
        ModelPreset(
            name="llama3.2-1b",
            hub_id="meta-llama/Llama-3.2-1B-Instruct",
            family="llama",
            params_b=1.24,
            license="llama3.2",
            gated=True,
            target_modules=ATTENTION + MLP,
            notes="Gated: accept Meta's license on the Hub, then run `hf auth login`.",
        ),
        ModelPreset(
            name="mistral-7b",
            hub_id="mistralai/Mistral-7B-Instruct-v0.3",
            family="mistral",
            params_b=7.25,
            license="apache-2.0",
            gated=False,
            target_modules=ATTENTION + MLP,
            recommended_4bit=True,
            notes="Larger classic baseline; QLoRA needs about 10 GB.",
        ),
    ]
}


def get_preset(name: str) -> ModelPreset:
    try:
        return PRESETS[name]
    except KeyError:
        known = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset {name!r}. Known presets: {known}.") from None


def missing_target_modules(module_names: list[str], targets: list[str] | str) -> list[str]:
    """Return the requested LoRA targets that match no layer of the model.

    ``module_names`` are the full dotted names from ``model.named_modules()``.
    A string target is treated the way PEFT treats it: ``"all-linear"`` always
    matches, any other string is a regex that must fully match some layer.
    """
    import re

    if isinstance(targets, str):
        if targets == "all-linear":
            return []
        return [] if any(re.fullmatch(targets, n) for n in module_names) else [targets]
    suffixes = {n.rsplit(".", 1)[-1] for n in module_names}
    return [t for t in targets if t not in suffixes]


def main() -> None:
    print(f"{'preset':<14}{'params':>8}  {'license':<11}{'access':<8}hub id")
    for p in PRESETS.values():
        access = "gated" if p.gated else "open"
        print(f"{p.name:<14}{p.params_b:>7.2f}B  {p.license:<11}{access:<8}{p.hub_id}")


if __name__ == "__main__":
    main()
