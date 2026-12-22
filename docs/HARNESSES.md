# Harnesses: Evaluation and Training Frameworks

"Harness" usually means the tooling wrapped around a model: something that runs it
in a controlled way and measures it. This page covers the evaluation harness this
project uses, and how its own training loop compares with the popular fine tuning
frameworks.

## Evaluation harness: EleutherAI lm-evaluation-harness

### Why a second kind of evaluation

`finetune.evaluate` answers one question: **did the model learn my task?** It does not
tell you whether fine tuning damaged everything else the model knew. That damage has
a name, **catastrophic forgetting**, and it is the classic risk of fine tuning.

`finetune.benchmark` checks for it. It runs public benchmarks on the base model and on
base plus adapter, and compares them. It uses
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), the open
source tool from EleutherAI behind the Hugging Face Open LLM Leaderboard. It loads LoRA
adapters directly through its `peft=` argument, so no merge step is needed.

```bash
pip install -r requirements-eval.txt
python -m finetune.benchmark --base Qwen/Qwen3.5-0.8B \
  --adapter outputs/qwen3.5-0.8b-support-lora \
  --tasks arc_easy,piqa --save docs/benchmark_qwen3.5.json
```

The default tasks are small and quick:

| Task | What it tests |
|---|---|
| `arc_easy` | Grade school science questions, multiple choice |
| `piqa` | Physical common sense ("how do you open a jar?"), two choices |

Any task name lm-eval knows can be passed with `--tasks`. A group such as `mmlu` prints one
row per subject and no total. Adapters from the DPO stage are refused, because lm-eval
would load them without the SFT adapter underneath.

### Reading the result honestly

Both models answer the same questions, so `benchmark.py` compares them question by
question and prints three things:

* **The change** in accuracy.
* **The 95% range of that change.** This is the part to read first. "-2 points, from -9 to
  +5" means that a loss of 9 points is still possible.
* **A verdict.** `better` or `worse` when the McNemar test gives p below 0.05, and
  `unclear` for everything else. The test is a little stricter than the range, so a
  borderline result can be `unclear` with a range that stops just beside zero.

`unclear` is not good news by itself. A short run cannot see a small loss, so it comes back
`unclear` even when the model did forget something. Only a narrow range around zero is
evidence that little was lost, and that takes thousands of questions. This is why the
command runs the whole test set unless you pass `--limit`.

Result for this repository's Qwen3.5 adapter on both whole test sets:

![Forgetting check](images/benchmark_forgetting.png)

PIQA did not move: a loss of more than about half a point is unlikely. ARC Easy went up by
3.3 points, and that is a real difference between these two models. What it does and does
not mean is in the [testing report](TESTING.md#forgetting-check).

## Training frameworks: how this project compares

This project builds its training loop directly on Hugging Face **TRL**, **PEFT** and
**transformers**, the same libraries most higher level frameworks are built on. That
keeps every step visible, which is the point of a study project. In production, teams
often reach for one of these instead:

| Framework | What it adds | Pick it when |
|---|---|---|
| [TRL](https://github.com/huggingface/trl) (used here) | `SFTTrainer`, DPO, GRPO and other trainers on top of transformers | You want full control and readable code |
| [Unsloth](https://github.com/unslothai/unsloth) | Hand written GPU kernels for faster LoRA and QLoRA training with less memory | Training speed on a single GPU matters |
| [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) | One YAML file drives the whole run, with many dataset formats and multi GPU support | You run many experiments and want config, not code |
| [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | Web interface and wide model coverage | You prefer a UI over scripts |

What carries over from this project to any of them:

* **Data checks** (`python -m finetune.data`) work on any JSONL, whatever trains on it.
* **Target module presets.** Each framework has its own defaults, and the architecture
  quirks in [MODELS.md](MODELS.md) apply everywhere.
* **Evaluation.** Held out testing and the forgetting check don't depend on how the
  adapter was trained. Any PEFT adapter works with `evaluate` and `benchmark`.
