# Supported Models

The project ships presets for current open models. A preset fills in the Hugging Face
id and, more importantly, the **LoRA target modules**, meaning the exact layer names
LoRA should attach to. Those names differ between architectures, and getting them
wrong either crashes training or, worse, silently trains only part of the model.

```bash
python -m finetune.models      # list every preset
```

```yaml
# configs/qwen3.5-0.8b-lora.yaml
preset: qwen3.5-0.8b           # fills model_name and lora.target_modules
dataset_path: data/support_sample.jsonl
output_dir: outputs/qwen3.5-0.8b-support-lora
```

## Presets

Sizes, licenses and access come from the Hugging Face Hub metadata (checked on
2026-12-03). Every open preset is tested against the model's real architecture in CI
(`test_preset_targets_exist_in_real_architecture`), which builds the model from its
config on the meta device without downloading any weights.

| Preset | Model | Size | License | Access | Suggested setup |
|---|---|---|---|---|---|
| `smollm2-135m` | HuggingFaceTB/SmolLM2-135M | 0.13B | Apache 2.0 | open | Laptop CPU, about 1 minute |
| `qwen3-0.6b` | Qwen/Qwen3-0.6B | 0.75B | Apache 2.0 | open | CPU or any GPU |
| `qwen3.5-0.8b` | Qwen/Qwen3.5-0.8B | 0.87B | Apache 2.0 | open | CPU (about 2.5 minutes here) or any GPU |
| `qwen3.5-4b` | Qwen/Qwen3.5-4B | 4.66B | Apache 2.0 | open | QLoRA, about 8 GB GPU |
| `smollm3-3b` | HuggingFaceTB/SmolLM3-3B | 3.08B | Apache 2.0 | open | QLoRA, about 6 GB GPU |
| `phi4-mini` | microsoft/Phi-4-mini-instruct | 3.84B | MIT | open | QLoRA, about 7 GB GPU |
| `gemma4-e2b` | google/gemma-4-E2B-it | 5.12B | Apache 2.0 | open | QLoRA, about 8 GB GPU |
| `llama3.2-1b` | meta-llama/Llama-3.2-1B-Instruct | 1.24B | Llama 3.2 | gated | Any GPU, accept the license first |
| `mistral-7b` | mistralai/Mistral-7B-Instruct-v0.3 | 7.25B | Apache 2.0 | open | QLoRA, about 10 GB GPU |

GPU memory figures are rough estimates for `max_seq_length` 1024 and batch size 4.

## Why each architecture needs its own targets

All of these were found by reading the real module tree of each model.

**Most models (Llama, Qwen3, SmolLM, Mistral).** Standard layer names: `q_proj`,
`k_proj`, `v_proj`, `o_proj` in attention and `gate_proj`, `up_proj`, `down_proj` in the
MLP. The classic list works.

**Phi-4 mini: fused layers.** Microsoft merges Q, K and V into one `qkv_proj` layer, and
gate and up into `gate_up_proj`. The classic list matches **nothing** here. Since v0.5 the
trainer checks the names before training and stops with the list of real layers.

**Qwen3.5: hybrid attention.** This is the most dangerous case. Only 6 of the 24 layers
use standard attention (`q_proj`). The other 18 use linear attention with different
names (`in_proj_qkv`, `in_proj_z`, `out_proj`). The classic list matches *some*
layers, so nothing fails, and the training run looks normal:

| Targets | LoRA parameters (attention) | Layers whose attention is adapted |
|---|---|---|
| Classic `q,k,v,o` | 1.08 M | **6 of 24** |
| Preset | 4.92 M | **24 of 24** |

**Gemma 4: multimodal checkpoint.** `gemma-4-E2B-it` also contains a vision encoder and
an audio encoder. `"all-linear"` would put LoRA on those too, wasting memory on a text
only task. The preset uses a regex that only matches layers inside `language_model`.

**Ministral 3 is not included.** At the time of writing, its checkpoint does not load
as a text model through `AutoModelForCausalLM` in transformers 5, which this pipeline
relies on.

## Results on the new models

Same data, same held out test set, CPU training:

| Model | Trainable | Training time | Exact match (base / tuned) | Token F1 (base / tuned) |
|---|---|---|---|---|
| SmolLM2 135M | 1.35 % | 81 s, 8 epochs | 0.17 / 0.50 | 0.26 / 0.61 |
| Qwen3.5 0.8B | 1.34 % | 146 s, 3 epochs | 0.00 / **0.67** | 0.11 / **0.77** |

![Model comparison](images/model_comparison.png)

These scores come from 6 questions, so they show that both models run and learn, and not
which one is better: the 95% intervals of the two tuned models (0.19 to 0.81 and 0.30 to
0.90) overlap almost completely. The forgetting check of the Qwen3.5 adapter is in
[HARNESSES.md](HARNESSES.md).

## Gated models

Llama models require accepting Meta's license on their Hugging Face page. Then log in
once on your machine:

```bash
hf auth login
```
