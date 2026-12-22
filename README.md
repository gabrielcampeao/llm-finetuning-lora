<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
  <img src="docs/images/logo.svg" alt="LoRA Tune" width="520">
</picture>

# LLM Fine Tuning with LoRA and QLoRA

**Teach a small language model your own task on one cheap GPU, or even a laptop CPU.<br/>Every result is measured, every design choice explained, every bug documented.**

![CI](https://github.com/gabrielcampeao/llm-finetuning-lora/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![Tests](https://img.shields.io/badge/tests-195%20passing-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-90%25-brightgreen)
![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

A general language model does not know your labels, your policies or your tone. Fine tuning teaches it, and LoRA makes that cheap: it trains about 1% of the weights and leaves the rest alone. This project is the whole path on hardware you may already own, from checking the data to testing whether the result is really better.

## What it does well, and what it does not

| Question | Measured result | Where |
|---|---|---|
| Does a small model learn a real task? | From 0% to **84.8%** on 3,080 bank messages with 77 possible intents, the average of five trainings | [public dataset](#measure-it-on-a-public-dataset) |
| Is that better than something simple? | Barely. A linear classifier on word counts gets 83.4%, so the gain is 1.3 points, with a 95% range from just above 0 to 2.6 | [public dataset](#measure-it-on-a-public-dataset) |
| What does it take? | About 6 minutes of training on a GTX 1050 Ti with 4 GB | [public dataset](#measure-it-on-a-public-dataset) |
| Does the model forget other things? | No loss found on 4,214 questions about science and everyday objects, with the Qwen3.5 0.8B demo model | [testing report](docs/TESTING.md#forgetting-check) |
| Does the second stage, DPO, help? | Not proven. It ranked 7 of 8 pairs correctly, the same as before | [demo results](#results-of-the-demo) |

**Good for** learning how fine tuning works, and for tasks where the answer is text in your own format. **Not worth it for** plain labels alone: the linear classifier above trains in seconds and stays within 3 points.

## Try it

The install downloads PyTorch, so it takes a few minutes. Training takes one or two, on a CPU:

```bash
git clone https://github.com/gabrielcampeao/llm-finetuning-lora.git
cd llm-finetuning-lora
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src                                  # Windows: set PYTHONPATH=src

python -m finetune.train --config configs/smollm-cpu.yaml
python -m finetune.infer --base HuggingFaceTB/SmolLM2-135M \
  --adapter outputs/smollm-support-lora \
  --instruction "Classify the sentiment of the message." --input "Loved it!"
```

It answers `Positive`. The [quick start](#quick-start) goes on from here: evaluation, the forgetting check, DPO and the charts.

## Where to start

| If you want to... | Read |
|---|---|
| Understand fine tuning, LoRA, QLoRA and DPO from scratch | [Study guide](docs/STUDY_GUIDE.md) |
| Run QLoRA on a free GPU | [Colab notebook](notebooks/qlora_colab.ipynb) |
| Know *why* each decision was made | [Design decisions](docs/DESIGN.md) |
| See how it was tested and the 19 bugs that were found | [Testing report](docs/TESTING.md) |
| Compare this with how OpenAI and Anthropic fine tune | [Industry practice](docs/INDUSTRY.md) |
| Pick a model (Qwen3.5, Gemma 4, Phi-4, SmolLM3, Llama, Mistral) | [Supported models](docs/MODELS.md) |
| Check for forgetting, or compare with Unsloth and Axolotl | [Harnesses](docs/HARNESSES.md) |
| Just run it | [Quick start](#quick-start) |

## How it works

![Pipeline overview](docs/images/pipeline_overview.png)

![LoRA diagram](docs/images/lora_diagram.png)

LoRA freezes the original weights and trains two thin matrices beside them. QLoRA also
stores the frozen part in 4 bits, so a 7B model fits in 6 to 10 GB of GPU memory
instead of 80.

![Loss masking](docs/images/loss_masking.png)

The model is graded only on the answer and the end token. The prompt is masked with
`-100`, so no effort goes into learning to repeat the template.

```mermaid
flowchart LR
    A[JSONL data] --> B[Validate<br/>and template]
    B --> C[Prompt / completion<br/>split]
    D[Base model] --> E{4 bit?}
    E -- yes --> F[NF4 quantization]
    E -- no --> G[bf16 / fp16 / fp32<br/>auto detected]
    F --> H[LoRA layers]
    G --> H
    C --> I[SFTTrainer]
    H --> I
    I --> J[Adapter + loss history]
    J --> K[Inference]
    J --> L[Evaluation<br/>on held out data]
```

## Quick start

You need Python 3.10 or newer. A GPU is optional: the CPU config trains in about a minute.

```bash
git clone https://github.com/gabrielcampeao/llm-finetuning-lora.git
cd llm-finetuning-lora
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src                                  # Windows: set PYTHONPATH=src

# 1. Check the data: format, size, duplicates, train/test leakage (milliseconds)
python -m finetune.data data/support_sample.jsonl --test data/support_test.jsonl

# 2. Train (CPU friendly config)
python -m finetune.train --config configs/smollm-cpu.yaml

# 3. Ask the trained model something
python -m finetune.infer --base HuggingFaceTB/SmolLM2-135M \
  --adapter outputs/smollm-support-lora \
  --instruction "Classify the sentiment of the message." --input "Loved it!"

# 4. Compare base vs fine tuned on held out questions
python -m finetune.evaluate --base HuggingFaceTB/SmolLM2-135M \
  --adapter outputs/smollm-support-lora \
  --data data/support_test.jsonl --save docs/eval_results.json

# 5. Check the model didn't forget general skills (optional extra, faster on a GPU;
#    add --limit 100 for a quick look)
pip install -r requirements-eval.txt
python -m finetune.benchmark --base HuggingFaceTB/SmolLM2-135M \
  --adapter outputs/smollm-support-lora --tasks arc_easy,piqa

# 6. Stage 2: DPO preference tuning on top of the SFT adapter
python -m finetune.train_dpo --config configs/smollm-dpo.yaml
python -m finetune.pref_eval --base HuggingFaceTB/SmolLM2-135M \
  --adapter outputs/smollm-support-lora --adapter outputs/smollm-support-dpo \
  --data data/support_preferences_test.jsonl

# 7. Redraw the charts from your own run
pip install -r requirements-dev.txt
python scripts/make_figures.py outputs/smollm-support-lora/log_history.json \
  docs/eval_results.json docs/images
```

To use another model, pick a preset: `python -m finetune.models` lists them, and
`configs/` has a ready file for each (Qwen3.5, Qwen3, SmolLM3, Phi-4 mini, Gemma 4).
The QLoRA configs need an NVIDIA GPU on Linux, Colab or WSL2.

### Measure it on a public dataset

The six questions above show that the pipeline runs. They cannot tell a good recipe from a
lucky one. [Banking77](https://huggingface.co/datasets/PolyAI/banking77) can: it has
messages from bank customers, 77 possible intents and 3,080 test questions with one right
answer each.

```bash
python -m finetune.public_data --out outputs/banking77 --per-intent 25
python -m finetune.data outputs/banking77/train.jsonl --test outputs/banking77/test.jsonl
python -m finetune.train --config configs/smollm-banking77.yaml
python -m finetune.evaluate --base HuggingFaceTB/SmolLM2-135M \
  --adapter outputs/smollm-banking77-lora \
  --data outputs/banking77/test.jsonl --max-new-tokens 16 --batch-size 32
```

On a GTX 1050 Ti with 4 GB, training takes about 6 minutes and the test 3 and a half. One
training can be lucky, so this table repeats it five times, each with other training messages:

| Model | Right answers, average | Lowest and highest |
|---|---|---|
| SmolLM2 135M, base | 0.0% | one run, nothing to train |
| SmolLM2 135M with LoRA | **84.8%** | 84.3% and 85.2% |
| Word counts and a linear classifier (TF-IDF, SVM) | 83.4% | 82.9% and 84.6% |

The base model scores zero because it does not know the names of the 77 intents. The last
row is the fair reference: it uses no language model and trains in seconds. LoRA beats it by
1.3 points, and the 95% range of that gain goes from just above 0 to 2.6. An earlier version of this
page said 2.6 points, from a single training that happened to be a good one.

Every answer behind the table is in [recipes_banking77.json](docs/recipes_banking77.json).
`scripts/compare_recipes.py` made it, and it compares other recipes the same way. The rules
of the comparison are in the [design notes](docs/DESIGN.md#26-how-are-fine-tuning-recipes-compared).

Repeat `--adapter` to compare several models. Each one is tested against the base model and
against the others, question by question.

### Installed commands

Installing the package puts every step on your PATH, so `PYTHONPATH` is no longer needed:

```bash
pip install -e .            # add ".[eval]" for the benchmark extra
lora-data data/support_sample.jsonl --test data/support_test.jsonl
lora-train --config configs/smollm-cpu.yaml
```

| Command | Module |
|---|---|
| `lora-data` | `finetune.data` |
| `lora-train` | `finetune.train` |
| `lora-dpo` | `finetune.train_dpo` |
| `lora-infer` | `finetune.infer` |
| `lora-eval` | `finetune.evaluate` |
| `lora-pref-eval` | `finetune.pref_eval` |
| `lora-benchmark` | `finetune.benchmark` |
| `lora-models` | `finetune.models` |
| `lora-public-data` | `finetune.public_data` |

## The example: a customer support assistant

An online store wants a model that answers in its own tone and follows its own
policies. `data/support_sample.jsonl` holds 32 examples (the minimum Amazon Bedrock accepts for Claude 3 Haiku) covering four kinds of task:

| Task | Example input | Expected output |
|---|---|---|
| Policy question | "Can I cancel an order?" + order status | The store's cancellation rule |
| Sentiment | "Third time I got the wrong item." | `Negative` |
| Summary | A long complaint | One line with a priority |
| Extraction | "My order 77123 hasn't arrived" | `77123` |

`data/support_test.jsonl` holds 6 more examples that are **never used in training**.
They show what the trained model does. Six questions are too few to measure how good it is.

### Results of the demo

These come from an actual training run in this repository (SmolLM2 135M, LoRA, laptop
CPU, about one minute), not from illustrations.

<table>
<tr>
<td><img src="docs/images/loss_curve.png" alt="Loss curve"/></td>
<td><img src="docs/images/eval_comparison.png" alt="Base vs fine tuned"/></td>
</tr>
</table>

On questions the model **never saw during training**, exact match went from 1 of 6 to
3 of 6 and token F1 from 0.26 to 0.61, while only **1.35 % of the weights** were trained.

**This is a demo, not a measurement.** With six questions the 95% interval of the tuned
score goes from 0.19 to 0.81, and two equally good models would show a gap this big half
of the time (McNemar test, p = 0.50). To find out whether a change to the training really
helps, use the [public test with 3,080 questions](#measure-it-on-a-public-dataset).

The same pipeline on the newer **Qwen3.5 0.8B** reaches **0.77 token F1** in under 3 minutes
on CPU. Trained again on a GPU and asked 4,214 questions about other subjects, it lost
nothing that could be measured. PIQA stayed the same, within about half a point, and ARC
Easy went up by 3 points:

<table>
<tr>
<td><img src="docs/images/model_comparison.png" alt="Model comparison"/></td>
<td><img src="docs/images/benchmark_forgetting.png" alt="Forgetting check"/></td>
</tr>
</table>

A second stage, **DPO preference tuning**, then teaches the model which of two answers is
better. On 8 held out pairs it pushed bad answers down a little (minus 0.26 log
probability) and left good ones in place. The SFT model already ranked 7 of the 8 pairs
correctly by implicit reward, and so did the DPO model, so this run shows the direction of
the training and not a better ranking:

<p align="center"><img src="docs/images/dpo_idea.png" alt="What DPO did" width="560"/></p>

## Project layout

```
llm-finetuning-lora/
├── configs/
│   ├── smollm-cpu.yaml        # 135M model, trains on a laptop CPU
│   ├── smollm-banking77.yaml  # 135M model on the public dataset, for a GPU
│   ├── qwen3.5-0.8b-lora.yaml # Qwen3.5, CPU or GPU
│   ├── qwen3-0.6b-lora.yaml
│   ├── smollm3-3b-qlora.yaml  # QLoRA configs for GPU
│   ├── phi4-mini-qlora.yaml
│   ├── gemma4-e2b-qlora.yaml
│   └── tinyllama-lora.yaml
├── data/
│   ├── support_sample.jsonl   # training data (32 examples)
│   ├── support_chat_sample.jsonl  # same task in OpenAI / Bedrock chat format
│   ├── support_test.jsonl     # held out test data (6 examples)
│   ├── support_preferences.jsonl       # DPO pairs: chosen vs rejected (32)
│   └── support_preferences_test.jsonl  # held out DPO pairs (8)
├── docs/
│   ├── STUDY_GUIDE.md         # concepts explained step by step
│   ├── DESIGN.md              # why every decision was made
│   ├── TESTING.md             # test strategy and bugs found
│   ├── INDUSTRY.md            # how OpenAI and Anthropic do it
│   ├── MODELS.md              # supported models and their quirks
│   ├── HARNESSES.md           # evaluation harness and training frameworks
│   └── images/                # charts and diagrams
├── notebooks/qlora_colab.ipynb  # QLoRA and DPO on a free Colab GPU
├── scripts/
│   ├── make_figures.py        # rebuilds the charts from a real run
│   └── compare_recipes.py     # recipes against each other, five seeds each
├── src/finetune/
│   ├── config.py              # YAML config with type checking
│   ├── data.py                # data loading, template, stop cleanup
│   ├── train.py               # SFT with LoRA / QLoRA
│   ├── train_dpo.py           # DPO stacked on the SFT adapter
│   ├── preferences.py         # preference data (own and OpenAI DPO format)
│   ├── pref_eval.py           # raw, per token and implicit reward accuracy
│   ├── infer.py               # generation with the adapter
│   ├── evaluate.py            # base vs fine tuned comparison
│   ├── models.py              # presets for 9 current open models
│   ├── benchmark.py           # forgetting check with lm-evaluation-harness
│   ├── metrics.py             # exact match, token F1, intervals and paired test
│   ├── public_data.py         # training and test files from Banking77
│   └── quality.py             # size, duplicate and leakage checks
└── tests/                     # 195 tests: unit, property based, CLI, end to end
```

## Features

| Feature | Why it matters |
|---|---|
| Instruction **and** chat (`messages`) datasets | Reuse data prepared for the OpenAI API or Amazon Bedrock without conversion |
| Dataset checks before training | Catches format errors, duplicates and train/test leakage in milliseconds |
| Completion only loss | The model is graded on answers, not on repeating the prompt |
| Automatic precision (bf16, fp16, fp32) | Same config runs on an A100, a free Colab T4 or a laptop CPU |
| Early stopping with a threshold | Stops on a real plateau and keeps the best checkpoint |
| Held out evaluation with saved predictions | Scores with a 95% interval, a paired test against the base model and every answer on file |
| Public test set (Banking77) | 3,080 questions, enough to see a difference of 2 or 3 points between two recipes |
| Version ranges with upper bounds | A new major library release can't silently break training |
| Presets for 9 current open models | Correct LoRA layers for Qwen3.5's hybrid attention, Phi-4's fused layers and Gemma 4's multimodal checkpoint |
| Forgetting check with lm-evaluation-harness | Shows how much the model may have lost at general tasks while learning yours |
| DPO preference tuning (SFT then DPO, as OpenAI recommends) | Teaches which of two answers is better; reads OpenAI's DPO file format too |
| Length fair preference metrics | Implicit reward accuracy, so long good answers aren't scored as failures |
| Colab notebook | QLoRA and DPO on a free T4 GPU, step by step |

## Testing

```bash
pip install -r requirements-dev.txt
make check        # lint, format, types, dataset check, unit tests (seconds)
make test-all     # everything, including end to end training (about a minute)
```

| Test layer | Count | What it proves |
|---|---|---|
| Unit and edge case | 149 | Each function handles normal and messy input |
| Property based (Hypothesis) | 7 | Rules that must hold for *any* input, checked on hundreds of random cases |
| Command line | 11 | The CLIs behave as a user would run them, exit codes included |
| End to end | 28 | SFT, DPO, stacked adapters, merging, generation, evaluation, benchmarks, chat data and early stopping with a real (tiny) model, plus every open preset checked against the real architecture |
| Static types (mypy) | 14 files | Type errors are caught before running anything |

CI runs on every push. It does lint, format, type and dataset checks plus the fast tests on
Python 3.10, 3.11 and 3.12, builds the package, and then installs PyTorch and runs the full
pipeline with a tiny model.
The [testing report](docs/TESTING.md) walks through all 19 bugs the tests found and
how each one was fixed.

## Roadmap

* [ ] Multi turn chat datasets with `apply_chat_template`
* [ ] ROUGE and LLM judge evaluation
* [ ] Experiment tracking with MLflow or Weights & Biases
* [ ] Export to GGUF for llama.cpp and Ollama

## References

* Hu et al., *LoRA: Low Rank Adaptation of Large Language Models* (2021), [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
* Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023), [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
* Kalajdzievski, *A Rank Stabilization Scaling Factor for Fine Tuning with LoRA* (2023), [arXiv:2312.03732](https://arxiv.org/abs/2312.03732)
* Liu et al., *DoRA: Weight Decomposed Low Rank Adaptation* (2024), [arXiv:2402.09353](https://arxiv.org/abs/2402.09353)
* Hugging Face [PEFT](https://github.com/huggingface/peft) and [TRL](https://github.com/huggingface/trl)

## Sister projects

| Project | What it answers |
|---|---|
| **llm-finetuning-lora** (this one) | Can a small model learn my task on one cheap GPU? |
| [raglab](https://github.com/gabrielcampeao/raglab) | Is the answer in my documents, and is it supported? |
| [guardrails](https://github.com/gabrielcampeao/guardrails) | How do I stop an attack while the agent runs? |
| [feint](https://github.com/gabrielcampeao/feint) | How often does an attack on my agent work? |

## License

MIT. See [`LICENSE`](LICENSE).

<div align="center">
<sub>Built by <a href="https://github.com/gabrielcampeao">Gabriel Campeão</a></sub>
</div>
