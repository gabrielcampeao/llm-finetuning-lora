<div align="center">

# 🧠 LLM Fine Tuning with LoRA and QLoRA

**Teach a language model your own task on a single GPU, or even a laptop CPU.<br/>Every design choice is explained, every bug found in testing is documented.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers%205-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT-LoRA%20%7C%20QLoRA-8A2BE2?style=for-the-badge)
![TRL](https://img.shields.io/badge/TRL-SFTTrainer-FF6F00?style=for-the-badge)

![CI](https://github.com/gabrielcampeao/llm-finetuning-lora/actions/workflows/ci.yml/badge.svg)
![Tests](https://img.shields.io/badge/tests-40%20passing-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-90%25-brightgreen)
![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

## Results from a real run

These come from an actual training run in this repository (SmolLM2 135M, LoRA, laptop
CPU, about one minute), not from illustrations.

<table>
<tr>
<td><img src="docs/images/loss_curve.png" alt="Loss curve"/></td>
<td><img src="docs/images/eval_comparison.png" alt="Base vs fine tuned"/></td>
</tr>
</table>

On questions the model **never saw during training**, exact match went from **0.17 to
0.50** and token F1 from **0.29 to 0.65**, while only **1.35 % of the weights** were trained.

## Where to start

| If you want to... | Read |
|---|---|
| Understand fine tuning, LoRA and QLoRA from scratch | 📘 [Study guide](docs/STUDY_GUIDE.md) |
| Know *why* each decision was made | 🧭 [Design decisions](docs/DESIGN.md) |
| See how it was tested and the 12 bugs that were found | 🧪 [Testing report](docs/TESTING.md) |
| Just run it | ⬇️ [Quick start](#quick-start) |

## How it works

![LoRA diagram](docs/images/lora_diagram.png)

LoRA freezes the original weights and trains two thin matrices beside them. QLoRA also
stores the frozen part in 4 bits, so a 7B model fits in 6 to 10 GB of GPU memory
instead of 80.

![Loss masking](docs/images/loss_masking.png)

The model is graded only on the answer and the end token. The prompt is masked with
`-100`, so no effort goes into learning to repeat the template.

```mermaid
flowchart LR
    A[📄 JSONL data] --> B[🧹 Validate<br/>and template]
    B --> C[✂️ Prompt / completion<br/>split]
    D[🤖 Base model] --> E{4 bit?}
    E -- yes --> F[NF4 quantization]
    E -- no --> G[bf16 / fp16 / fp32<br/>auto detected]
    F --> H[➕ LoRA layers]
    G --> H
    C --> I[🏋️ SFTTrainer]
    H --> I
    I --> J[💾 Adapter + loss history]
    J --> K[🔮 Inference]
    J --> L[📊 Evaluation<br/>on held out data]
```

## Quick start

You need Python 3.10 or newer. A GPU is optional: the CPU config trains in about a minute.

```bash
git clone https://github.com/gabrielcampeao/llm-finetuning-lora.git
cd llm-finetuning-lora
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src                                  # Windows: set PYTHONPATH=src

# 1. Check the data (milliseconds)
python -m finetune.data data/support_sample.jsonl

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

# 5. Redraw the charts from your own run
pip install -r requirements-dev.txt
python scripts/make_figures.py outputs/smollm-support-lora/log_history.json \
  docs/eval_results.json docs/images
```

With an NVIDIA GPU on Linux, Colab or WSL2, use `configs/tinyllama-lora.yaml` for
QLoRA on a 1.1B model.

## The example: a customer support assistant

An online store wants a model that answers in its own tone and follows its own
policies. `data/support_sample.jsonl` holds 20 examples covering four kinds of task:

| Task | Example input | Expected output |
|---|---|---|
| Policy question | "Can I cancel an order?" + order status | The store's cancellation rule |
| Sentiment | "Third time I got the wrong item." | `Negative` |
| Summary | A long complaint | One line with a priority |
| Extraction | "My order 77123 hasn't arrived" | `77123` |

`data/support_test.jsonl` holds 6 more examples that are **never used in training**.
They are only used to measure the result honestly.

## Project layout

```
llm-finetuning-lora/
├── configs/
│   ├── smollm-cpu.yaml        # 135M model, trains on a laptop CPU
│   └── tinyllama-lora.yaml    # 1.1B model, QLoRA on a GPU
├── data/
│   ├── support_sample.jsonl   # training data (20 examples)
│   └── support_test.jsonl     # held out test data (6 examples)
├── docs/
│   ├── STUDY_GUIDE.md         # concepts explained step by step
│   ├── DESIGN.md              # why every decision was made
│   ├── TESTING.md             # test strategy and bugs found
│   └── images/                # charts and diagrams
├── scripts/make_figures.py    # rebuilds the charts from a real run
├── src/finetune/
│   ├── config.py              # YAML config with type checking
│   ├── data.py                # data loading, template, stop cleanup
│   ├── train.py               # training with LoRA / QLoRA
│   ├── infer.py               # generation with the adapter
│   ├── evaluate.py            # base vs fine tuned comparison
│   └── metrics.py             # exact match and token F1
└── tests/                     # 40 tests: unit, edge case, end to end
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q -m "not integration"      # fast, no PyTorch needed
pytest -q --cov=finetune            # everything, including end to end training
```

CI runs two jobs on every push. The first does lint, data validation and unit tests
in seconds. The second installs PyTorch and runs the full pipeline with a tiny model.
The [testing report](docs/TESTING.md) walks through all 12 bugs the tests found and
how each one was fixed.

## Roadmap

* [ ] Chat format datasets with `apply_chat_template`
* [ ] ROUGE and LLM judge evaluation
* [ ] Experiment tracking with MLflow or Weights & Biases
* [ ] Export to GGUF for llama.cpp and Ollama

## References

* Hu et al., *LoRA: Low Rank Adaptation of Large Language Models* (2021), [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
* Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023), [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
* Hugging Face [PEFT](https://github.com/huggingface/peft) and [TRL](https://github.com/huggingface/trl)

## License

MIT. See [`LICENSE`](LICENSE).

<div align="center">
<sub>Built by <a href="https://github.com/gabrielcampeao">Gabriel Campeão</a></sub>
</div>
