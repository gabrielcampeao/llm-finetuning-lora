# Design Decisions

This document explains **why** the project is built the way it is. Each decision lists the
question, the answer, the alternatives considered and the trade-off accepted.

---

## 1. Why fine-tuning at all (and not only prompting or RAG)?

| Technique | Changes | Best for |
|---|---|---|
| Prompt engineering | Nothing in the model | Quick prototypes, few rules |
| RAG | The *context* sent at query time | Up-to-date or large knowledge bases |
| **Fine-tuning** | The model's *weights* | Consistent tone, format, task behavior |

**Decision:** fine-tune to teach *behavior* (support tone, short classification labels,
order-number extraction). Facts that change often (prices, stock) belong in RAG.
**Trade-off:** fine-tuning needs curated data and a GPU; it does not keep knowledge fresh.

## 2. Why LoRA instead of full fine-tuning?

Full fine-tuning updates every weight: a 7B model needs ~80 GB+ of VRAM and produces a
~14 GB checkpoint per experiment. LoRA freezes the base weights `W` and learns a low-rank
update `ΔW = B·A` (rank `r ≪ d`).

- Trains **< 1 %** of parameters → fits on a single consumer GPU.
- Output is a **~10–50 MB adapter**: cheap to store, version and swap per customer/task.
- The base model is untouched, which reduces *catastrophic forgetting*.

**Alternatives:** full FT (too expensive), prefix/prompt tuning (usually weaker on
generation tasks), adapters (extra inference latency; LoRA can be merged → zero overhead).

## 3. Why QLoRA (4-bit) as the default?

Loading the frozen base model in 4-bit **NF4** cuts memory ~4× while LoRA weights train in
bf16, so quality stays close to 16-bit LoRA (Dettmers et al., 2023).

- `nf4`: a 4-bit type designed for normally distributed weights.
- `double_quant`: also quantizes the quantization constants (~0.4 bit/param saved).
- `prepare_model_for_kbit_training`: enables gradient checkpointing and stabilizes layer norms.

**Trade-off:** `bitsandbytes` needs a CUDA GPU on Linux/WSL2, and steps are slightly
slower. That is why `use_4bit` is a config switch and training **fails fast** with a clear
message when 4-bit is requested without CUDA.

## 4. Why TinyLlama-1.1B in the example?

The goal of the example is that **anyone can reproduce it** on a free Colab T4 or an 8 GB
GPU in minutes. The same config works for Llama/Mistral/Qwen by changing `model_name`
(and `target_modules` if layer names differ).

## 5. Why these LoRA hyperparameters?

| Parameter | Value | Reasoning |
|---|---|---|
| `r` | 16 | Common sweet spot; 8 is often enough for style, 32–64 for harder tasks |
| `alpha` | 32 | Rule of thumb `alpha = 2r`; the update is scaled by `alpha / r` |
| `dropout` | 0.05 | Light regularization; small datasets overfit fast |
| `target_modules` | `q,k,v,o_proj` | All attention projections: better than `q,v` only at small extra cost |
| `learning_rate` | 2e-4 | LoRA tolerates ~10× higher LR than full FT because few weights move |
| scheduler | cosine + 3 % warmup | Warmup avoids early divergence; cosine decays smoothly |
| batch | 4 × 4 accumulation | Effective batch 16 without the memory cost of a real batch of 16 |

## 6. Why JSONL with `instruction / input / output`?

- **JSONL**: one record per line → streamable, diff-friendly in Git, errors map to a line.
- **Alpaca schema**: widely used, so public datasets can be reused with no conversion.
- Optional `input` separates the *task* from the *data* (e.g. "Classify the sentiment"
  vs. the message itself), which helps the model generalize the task.

**Alternative:** chat format (`messages: [...]`) with `apply_chat_template`. Better for
multi-turn assistants; listed in the roadmap.

## 7. Why append the EOS token to every training example?

Without EOS the model never learns *where an answer ends* and keeps generating invented
`### Instruction:` blocks at inference. One token fixes it.

## 8. Why validate data before loading the model?

Downloading and loading a model takes minutes and gigabytes. A typo on line 812 of the
dataset should fail in **milliseconds**, with the line number. Hence:

- `load_jsonl` validates every record and reports `Line N: ...`.
- `python -m finetune.data <file>` validates a dataset as a standalone step (CI-friendly).
- `train.py` loads data **before** importing torch or downloading weights.

## 9. Why YAML + dataclasses for configuration?

- Experiments are reproducible files under version control, not long shell commands.
- Typed dataclasses reject **unknown keys** (`learning_rat:` → error), so a typo can't
  silently fall back to a default and waste a training run.
- `validate()` encodes invariants (e.g. `val_split ∈ [0, 1)`).

## 10. Why lazy (in-function) imports of torch/transformers?

The pure-Python parts (config, data, metrics) are imported by the tests. Keeping heavy
imports inside `main()` means **CI installs only `pytest`, `ruff` and `pyyaml`** and runs in
seconds on a CPU runner, with no 2 GB PyTorch download.

## 11. Why only create a validation split with ≥ 10 records?

With 3 or 4 evaluation examples the loss is noise and only steals training data. Below the
threshold the trainer skips evaluation instead of reporting misleading numbers.

## 12. Why exact match + token F1 for evaluation?

- **Exact match** fits closed answers (sentiment labels, order numbers).
- **Token F1** (SQuAD-style) gives partial credit for free-text answers.
- Both are dependency-free and deterministic; `evaluate.py` compares **base vs.
  fine-tuned** on the same data with greedy decoding so the difference comes from training,
  not sampling randomness.

**Known limit:** lexical metrics miss paraphrases. LLM-as-judge or ROUGE are on the roadmap.

## 13. Why these tests and this CI?

Tests cover the logic that is cheap to get wrong and expensive to discover late: prompt
template, data validation, config validation and metrics. GPU training itself is not
unit-tested (non-deterministic, slow, hardware-bound); it is validated by running the
example. CI runs `ruff` + `pytest` on every push with read-only permissions.

## 14. What is intentionally out of scope?

- Multi-GPU / DeepSpeed / FSDP: adds complexity not needed for adapters on ≤ 8B models.
- Experiment tracking servers (W&B/MLflow): `report_to` is one line to switch on.
- Serving: merge the adapter (`--merge`) and serve with vLLM / TGI / Ollama.
