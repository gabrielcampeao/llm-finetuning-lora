<div align="center">

# 🧠 LLM Fine-Tuning with LoRA / QLoRA

**A lean, reproducible pipeline to specialize Large Language Models for your own domain, with the reasoning behind every design choice.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT-LoRA%20%7C%20QLoRA-8A2BE2?style=for-the-badge)
![CUDA](https://img.shields.io/badge/CUDA-GPU-76B900?style=for-the-badge&logo=nvidia&logoColor=white)

![CI](https://github.com/gabrielcampeao/llm-finetuning-lora/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-green)
![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)
![Tests](https://img.shields.io/badge/tests-19%20passing-brightgreen)
![Status](https://img.shields.io/badge/status-active-success)

</div>

---

## 📑 Table of Contents

- [What is fine-tuning?](#-what-is-fine-tuning)
- [LoRA and QLoRA](#-lora-and-qlora)
- [Pipeline architecture](#-pipeline-architecture)
- [Project structure](#-project-structure)
- [Quick start](#-quick-start)
- [Worked example: customer-support assistant](#-worked-example-customer-support-assistant)
- [Hyperparameters](#-hyperparameters)
- [FAQ: why was it built this way?](#-faq-why-was-it-built-this-way)
- [Testing and quality](#-testing-and-quality)
- [Roadmap](#-roadmap)

---

## 📘 What is fine-tuning?

A pre-trained LLM (Llama, Mistral, TinyLlama...) learned general language from trillions of tokens. **Fine-tuning** continues that training on a **small, task-specific** dataset so the model:

| Goal | Example |
|---|---|
| Learns a **domain** | legal, medical, e-commerce support |
| Follows a **format** | JSON output, one-word labels, fixed templates |
| Adopts a **behavior** | concise answers, company tone, company policies |

> **Fine-tuning vs. RAG:** RAG injects *knowledge* at query time; fine-tuning changes the model's *behavior*. Production systems often combine both.

Full fine-tuning updates **every** weight, which is slow and expensive and needs several GPUs. This project uses **PEFT** (*Parameter-Efficient Fine-Tuning*) instead.

## ⚡ LoRA and QLoRA

**LoRA (Low-Rank Adaptation)** freezes the original weights `W` and trains two small matrices `A` and `B`:

```
W' = W + ΔW = W + (α / r) · B · A        where  B ∈ ℝ^(d×r),  A ∈ ℝ^(r×k),  r ≪ d
```

- Trains **< 1 %** of parameters.
- Produces a small *adapter* (MBs) that can be swapped or merged into the base model.

**QLoRA** loads the frozen base model in **4-bit (NF4)** and trains LoRA on top, cutting memory by ~4×.

| Method | Trained params | VRAM (7B model) | Artifact size |
|---|---|---|---|
| Full fine-tuning | 100 % | ~80 GB+ | ~14 GB |
| LoRA (bf16) | ~0.5 % | ~16–20 GB | ~30 MB |
| **QLoRA (4-bit)** | ~0.5 % | **~6–10 GB** | ~30 MB |

## 🏗 Pipeline architecture

```mermaid
flowchart LR
    A[📄 JSONL dataset<br/>instruction / input / output] --> B[🧹 Validation +<br/>prompt template]
    B --> C[🔤 Tokenization]
    D[🤖 Base model<br/>HF Hub] --> E{use_4bit?}
    E -- yes --> F[NF4 quantization<br/>bitsandbytes]
    E -- no --> G[bf16 / fp32]
    F --> H[➕ LoRA injection<br/>PEFT]
    G --> H
    C --> I[🏋 SFTTrainer<br/>TRL]
    H --> I
    I --> J[💾 LoRA adapter]
    J --> K[🔮 Inference / merge]
    J --> L[📊 Evaluation<br/>base vs. fine-tuned]
```

## 📂 Project structure

```
llm-finetuning-lora/
├── configs/
│   └── tinyllama-lora.yaml     # experiment hyperparameters
├── data/
│   └── support_sample.jsonl    # sample dataset (20 records)
├── docs/
│   └── DESIGN.md               # design decisions and their rationale
├── src/finetune/
│   ├── config.py               # YAML loading + validation
│   ├── data.py                 # JSONL loading, prompt template, validation CLI
│   ├── train.py                # SFT training with LoRA/QLoRA
│   ├── infer.py                # generation with the adapter
│   ├── evaluate.py             # base vs. fine-tuned comparison
│   └── metrics.py              # exact match + token F1
├── tests/                      # unit tests (no GPU needed)
└── .github/workflows/ci.yml    # lint + tests on every push
```

## 🚀 Quick start

**Requirements:** Python 3.10+, an NVIDIA GPU with CUDA (QLoRA requires Linux/WSL2). For CPU-only runs set `use_4bit: false`.

```bash
git clone https://github.com/gabrielcampeao/llm-finetuning-lora.git
cd llm-finetuning-lora

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src

# 1) Validate the dataset (milliseconds, no GPU)
python -m finetune.data data/support_sample.jsonl

# 2) Train
python -m finetune.train --config configs/tinyllama-lora.yaml

# 3) Try the fine-tuned model
python -m finetune.infer \
  --base TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --adapter outputs/tinyllama-support-lora \
  --instruction "Can I cancel an order?" \
  --input "Order #50001, status: picking"

# 4) Measure the gain: base vs. fine-tuned
python -m finetune.evaluate \
  --base TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --adapter outputs/tinyllama-support-lora \
  --data data/support_sample.jsonl
```

> 💡 No local GPU? Run it on **Google Colab** (free T4) by cloning the repository in a cell.

## 🛒 Worked example: customer-support assistant

**Scenario:** an online store wants a model that answers customers **in its own tone and following its own policies**.

**1. Data:** each line of `data/support_sample.jsonl`:

```json
{"instruction": "Can I cancel an order?",
 "input": "Order #48213, status: picking",
 "output": "Yes. Orders in picking can be cancelled under My Orders > Cancel. The refund is issued within 7 business days."}
```

The dataset mixes four task types on purpose (FAQ answers, sentiment classification, complaint summarization, order-number extraction), so one adapter learns several behaviors.

**2. Template:** each record becomes the text the model learns to complete:

```text
### Instruction:
Can I cancel an order?

### Input:
Order #48213, status: picking

### Response:
Yes. Orders in picking can be cancelled under My Orders > Cancel. ...</s>
```

The trailing `</s>` (EOS) teaches the model **where to stop**.

**3. Expected behavior** (illustrative):

| Prompt | Base model | After fine-tuning |
|---|---|---|
| "Which payment methods do you accept?" | Generic answer unrelated to the store | "We accept credit cards (up to 12 installments), debit cards, PayPal and bank transfer." |
| "Classify: *third time I received the wrong item*" | A paragraph about emotions | "Negative" |
| "Extract the order number: *my order 77123 hasn't arrived*" | Rephrases the message | "77123" |

**4. Evaluation output format:**

```
model         exact_match    token_f1
base                0.xxx       0.xxx
fine-tuned          0.xxx       0.xxx
```

> ⚠️ The 20-record sample only demonstrates the workflow. Real projects need **hundreds to thousands** of reviewed examples and a **held-out** test set that was not used for training.

## 🎛 Hyperparameters

| Parameter | Value | Effect |
|---|---|---|
| `lora.r` | 16 | Adapter rank: higher means more capacity and more memory |
| `lora.alpha` | 32 | Update scale (`alpha / r`); rule of thumb `2 × r` |
| `lora.target_modules` | `q,k,v,o_proj` | Attention layers that receive LoRA |
| `learning_rate` | 2e-4 | Typical for LoRA (much higher than full FT) |
| `gradient_accumulation_steps` | 4 | Effective batch = `batch_size × 4` |
| `use_4bit` | true | Enables QLoRA |

## ❓ FAQ: why was it built this way?

Short answers below. The full reasoning, with alternatives and trade-offs, is in [`docs/DESIGN.md`](docs/DESIGN.md).

<details>
<summary><b>Why LoRA instead of full fine-tuning?</b></summary>

LoRA trains under 1 % of the weights, fits on one consumer GPU and produces an adapter of a few MB instead of a 14 GB checkpoint. The base model stays frozen, which reduces catastrophic forgetting, and the adapter can be merged in for zero inference overhead.
</details>

<details>
<summary><b>Why QLoRA by default?</b></summary>

4-bit NF4 quantization cuts the base model's memory ~4× with quality close to 16-bit LoRA. It is a config switch because `bitsandbytes` needs CUDA. Training stops with a clear error if 4-bit is requested without a GPU.
</details>

<details>
<summary><b>Why validate the dataset before loading the model?</b></summary>

Loading a model costs minutes and gigabytes. A broken line in the dataset should fail in milliseconds and give its line number. `train.py` validates the data before it imports PyTorch, and `python -m finetune.data` validates a file on its own.
</details>

<details>
<summary><b>Why is torch imported inside functions?</b></summary>

Config, data and metrics are pure Python. Lazy imports let CI test them with only `pytest`, `ruff` and `pyyaml`, in seconds on a CPU runner, with no 2 GB PyTorch install.
</details>

<details>
<summary><b>Why does an unknown config key raise an error?</b></summary>

A typo like `learning_rat:` would otherwise be ignored silently and waste a GPU run on default values. Failing fast is cheaper.
</details>

<details>
<summary><b>Why greedy decoding in evaluation?</b></summary>

Deterministic output means the base vs. fine-tuned difference comes from training, not from sampling randomness.
</details>

<details>
<summary><b>When should I NOT fine-tune?</b></summary>

When the problem is missing or changing **knowledge** (prices, docs, stock), use RAG. When a good prompt already solves it, keep the prompt. Fine-tune for consistent **behavior** at scale.
</details>

## ✅ Testing and quality

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

19 unit tests cover the prompt template, dataset validation, config validation and evaluation metrics. They run in under a second with no GPU. GitHub Actions runs lint and tests on every push.

## 🗺 Roadmap

- [ ] Chat-format datasets (`messages`) with `apply_chat_template`
- [ ] Train only on response tokens (completion-only loss)
- [ ] ROUGE / LLM-as-judge evaluation
- [ ] Experiment tracking (MLflow / W&B)
- [ ] GGUF export (llama.cpp / Ollama)

## 📚 References

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021): [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023): [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- [Hugging Face PEFT](https://github.com/huggingface/peft) · [TRL](https://github.com/huggingface/trl)

## 📄 License

Distributed under the MIT License. See [`LICENSE`](LICENSE).

---

<div align="center">
Built by <a href="https://github.com/gabrielcampeao">Gabriel Campeão</a>
</div>
