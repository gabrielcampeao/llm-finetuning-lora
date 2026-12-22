# Testing Report

This page records how the project was tested and every bug the testing turned up.
Each bug lists what happened, why it happened, how it was fixed and which test
now guards against it, so you can learn from each one.

## How it was tested

The project went through four layers of testing, from cheapest to most realistic.

| Layer | What it checks | Tool | Needs a GPU? |
|---|---|---|---|
| Unit tests | Prompt template, data validation, config parsing, metrics, helpers | `pytest` | No |
| Edge case tests | Inputs real users produce by accident (BOM, wrong types, odd YAML) | `pytest` | No |
| Integration tests | The full path: train, save, load, generate, evaluate | `pytest -m integration` with a tiny random Llama | No |
| Property based tests | Rules that must hold for any input (bounds, symmetry, idempotence) | `hypothesis` | No |
| CLI tests | Commands run in a real subprocess, exit codes included | `subprocess` + `pytest` | No |
| Static typing | Type errors across the package | `mypy` | No |
| Real training run | That the model actually learns something useful | SmolLM2 135M on CPU, 8 epochs | No |

Final numbers on 2026-12-22:

* **195 tests**, all passing, plus `mypy` with no type errors
* **90 % line coverage** of `src/finetune`
* Real run: validation loss went from **3.85 to 3.55**, and on the held out test set
  exact match rose from **0.17 to 0.50** and token F1 from **0.26 to 0.61**
* Public test, Banking77 with 3,080 questions: **0.0% to 84.8%** on average over five
  trainings, against 83.4% for a linear classifier on word counts

![Loss curve](images/loss_curve.png)

![Evaluation](images/eval_comparison.png)

## Bugs found and fixed

### Bug 1. Training crashed: `warmup_ratio` no longer exists

**What happened.** `SFTConfig.__init__() got an unexpected keyword argument 'warmup_ratio'`.
Training never started.

**Why.** `requirements.txt` only had lower bounds (`transformers>=4.44`). Pip installed
transformers 5, where `warmup_ratio` was removed.

**Fix.** `train.py` now converts the ratio into a step count itself (`warmup_steps()`),
which works on every version. The function is unit tested.

**Lesson.** A version range with no ceiling is a time bomb in fast moving ML libraries.

### Bug 2. `max_seq_length` was renamed to `max_length`

**What happened.** The same kind of crash, one line later.

**Why.** TRL 1.x renamed the argument.

**Fix.** The code uses `max_length`. The user facing YAML key stays `max_seq_length`,
so existing configs keep working.

### Bug 3. `torch_dtype` is deprecated

**What happened.** A warning on every run, and an error waiting to happen in the next
major release.

**Fix.** The code now uses `dtype`. Upper version bounds were also added to
`requirements.txt` so the next major release can't break the script silently.

### Bug 4. bf16 crashed on GPUs that don't support it

**What happened.** The code set `bf16=True` whenever a GPU existed. The free Colab T4,
which the README itself recommends, has no bf16 support, so training would crash
right away.

**Fix.** `choose_precision()` picks bf16 on Ampere and newer GPUs, fp16 on older
ones and fp32 on CPU. All three cases are unit tested.

### Bug 5. The model never stopped talking

**What happened.** Looking at the raw predictions showed answers like:

```text
Negative

### Instruction:
Classify the sentiment of the message.
...
```

The correct answer was in there, but the extra text made every metric count it as
wrong.

**Why.** Small or barely trained models often ignore the end token and keep copying
the template they saw during training.

**Fix.** `clean_generation()` cuts the output at the first new `###` line. This is the
same idea as stop sequences in production APIs, and it applies equally to the base
model and the fine tuned one, so the comparison stays fair.

### Bug 6. The model was also learning the questions

**What happened.** The loss was computed over the whole text, prompt included. The
model spent part of its capacity learning to repeat "### Instruction:" instead of
learning to answer.

**Fix.** The dataset is now passed as `prompt` and `completion` with
`completion_only_loss=True`. I checked the tokenized output by hand. The prompt
tokens get the label `-100`, which tells PyTorch to skip them, and only the answer
plus one end token is graded. See the [study guide](STUDY_GUIDE.md#6-which-tokens-are-graded).

### Bug 7. `learning_rate: 2e-4` was read as text

**What happened.** PyYAML follows YAML 1.1, where `2e-4` without a dot is a **string**.
Training would crash later with a confusing `TypeError`.

**Fix.** `load_config()` converts numeric fields to their declared type and names the
field when a value really is not a number (`lora.r must be int, got 'sixteen'`).

### Bug 8. Files saved by Notepad or Excel failed on line 1

**What happened.** Windows tools often save UTF-8 with a hidden BOM character at the
start, so `json.loads` failed on the very first line.

**Fix.** Files are opened with `utf-8-sig`, which accepts both forms.

### Bug 9. A JSON line that was not an object crashed

**What happened.** A line like `["a", "b"]` raised `AttributeError: 'list' object has
no attribute 'get'`, which says nothing useful.

**Fix.** It now says `Line 1: expected a JSON object, got list.`

### Bug 10. Numeric answers broke training

**What happened.** `{"output": 77123}` reached the tokenizer as an integer.

**Fix.** Every value is converted to text when the file is loaded.

### Bug 11. Long examples vanished without a warning

**What happened.** During training TRL printed "Dropping fully masked examples".
When an example is longer than `max_seq_length`, its answer gets cut off, and TRL
throws the whole example away without saying which one.

**Fix.** `count_too_long()` checks every example before training starts and prints
a warning with the count, so data never disappears unnoticed.

### Bug 12. A test that could never fail

**What happened.** `test_base_model_weights_are_frozen` checked that only LoRA weights
were trainable. But a model loaded for inference has *no* trainable weights at all,
so the test passed no matter what.

**Fix.** It was replaced by a test that checks the `lora_A` and `lora_B` layers were
actually loaded. A test that can't fail gives you false confidence, which is worse
than having no test.

### Bug 13. The test set leaked into training

**What happened.** The new leakage check, modeled on OpenAI's rule that the same data
should not be in both the training and validation files, failed on this repository's
own data: `ERROR: 1 test examples also appear in training: [6]`. The test question "How
do I talk to a human agent?" was copied word for word from the training set.

**Why it matters.** The model had already seen that answer, so getting it right
measured memory, not skill. The evaluation numbers were slightly inflated.

**Fix.** The example was replaced by a new question, the check runs in CI, and a test
asserts the shipped files never overlap. The numbers above come from the clean split.

### Bug 14. Early stopping that never stops

**What happened.** A test expected early stopping to end a 30 epoch run on a model
that had clearly stopped learning. It ran all 30 epochs.

**Why.** Printing the validation loss showed `10.3623, 10.3622, 10.3621...`. It kept
falling by about 0.0001 per epoch. With no threshold, every tiny drop counts as
"improvement", so the patience counter keeps resetting.

**Fix.** A new `early_stopping_threshold` setting (default 0.01): smaller drops count as
no improvement. The test now passes for the right reason. The failing test was
right and the design was wrong, which is exactly why the test was worth writing.

### Bug 15. Qwen3.5 answered correctly, then kept talking

**What happened.** After training Qwen3.5 0.8B, the answers looked like this:

```text
Negative
assistant
<think>
Thinking Process: ...
```

The first word was right, but the metrics counted the whole thing as wrong.

**Why.** Training appends the tokenizer's end token (`<|im_end|>`) to every answer, so
the model learned to emit it. But Qwen3.5 ships without a `generation_config.json`, so
`generate()` only stopped on a *different* end token taken from the model config. The
model said "I'm done" in a language the generator wasn't listening for.

**Fix.** `infer.stop_token_ids()` stops on both the tokenizer's end token and the
model's. The test was written first and failed before the fix. The tuned model's exact
match went from 0.33 to **0.67** with no retraining, because the answers had been right
all along.

### Bug 16. The old config silently trained a quarter of Qwen3.5

**What happened.** Qwen3.5 mixes two kinds of attention layers with different names.
Our original `target_modules: [q_proj, k_proj, v_proj, o_proj]` matched only the 6
standard attention layers and skipped the 18 linear attention ones. Nothing failed,
because 6 layers did match.

**How it was found.** By listing the real layer names of each new model on the meta
device (no weights downloaded) instead of trusting a default list.

**Fix.** Per model presets (`finetune/models.py`, explained in [MODELS.md](MODELS.md)),
a check that stops training when a requested layer name doesn't exist, and an
integration test that checks every open preset against the real architecture.

### Bug 17. A preference metric that favored short answers

**What happened.** After DPO, the first preference accuracy test showed **no change at
all**: 0.625 for the base model, the SFT model and the DPO model alike.

**How it was found.** Instead of concluding "DPO didn't work", each of the 8 held out
pairs was printed with its word counts. All 3 failures had the same shape: the good
answer was 20 words and the bad one 5 or 6.

**Why.** The metric summed the log probabilities of each answer's tokens. Each token
adds a negative number, so longer answers always score lower, whatever they say.

**Fix.** Two fairer metrics were added: log probability **per token**, and the
**implicit reward**, which measures how much each answer gained relative to the
reference model. That's what DPO actually optimizes, and since both models score
the same tokens, length cancels out. By that measure DPO ranked 7 of 8 pairs
correctly. A test (`test_raw_sum_is_biased_toward_short_answers`) pins the bias down.

**Lesson.** When a metric says nothing changed, check the metric before you blame the
model.

### Bug 18. Older GPUs trained in a format they only imitate

**What happened.** Bug 4 was only half fixed. `torch.cuda.is_bf16_supported()` answers
yes on a GTX 1050 Ti, and by the same check on the free Colab T4, because torch can
imitate bf16 there. Training ran, just slower than it had to.

**How it was found.** By timing 20 training steps of SmolLM2 135M on the GTX 1050 Ti, with
rank 16 LoRA and batches of 16 by 96 tokens.

| Format | Seconds per step | Peak memory |
|---|---|---|
| fp32 | 0.80 | 2,879 MB |
| fp16 | 0.79 | 2,127 MB |
| bf16, imitated | 1.11 | 2,458 MB |

**Fix.** `detect_precision()` asks torch with `including_emulation=False`, so these GPUs
use fp16. A test runs it against a GPU that imitates bf16.

### Bug 19. Qwen3.5 stopped on a GPU before the first step

**What happened.** On Windows with an NVIDIA GPU, training Qwen3.5 ended with
`ModuleNotFoundError: No module named 'triton'`. This project never asks for triton.

**How it was found.** By running the quick start on a GPU. The first runs of this project
were on a CPU, where the problem does not show up.

**Why.** Recent transformers versions download faster layers ("kernels") from the Hugging
Face Hub and run them by default. The one for the linear attention of Qwen3.5 needs triton,
which a plain install does not bring.

**Fix.** The package sets `USE_HUB_KERNELS=NO` unless you set it yourself. Results then
depend only on the installed versions, and no code is downloaded in the middle of a run.
With triton installed, `USE_HUB_KERNELS=YES` turns the faster layers back on.

## Forgetting check

Learning a new task can make a model worse at what it already knew. The Qwen3.5 0.8B
adapter was checked on two public benchmarks with lm-evaluation-harness, using every
question of both test sets:

| Benchmark | Questions | Base | Fine tuned | Change in points (95% interval) | Verdict |
|---|---|---|---|---|---|
| ARC Easy (science questions) | 2,376 | 0.616 | 0.649 | +3.3 (+2.5 to +4.2) | better |
| PIQA (physical common sense) | 1,838 | 0.695 | 0.695 | +0.1 (-0.5 to +0.6) | unclear |

![Forgetting check](images/benchmark_forgetting.png)

**PIQA** shows no loss, and the interval says how sure that is: a drop of more than about
half a point is unlikely. The first version of this report used 100 questions, where the
margin is around 9 points, so it could not have seen a loss of 5.

**ARC Easy** went up, and chance does not explain it (p < 0.001). That does not mean the
model learned science. The training data has only support messages, so a likely reason is
that training on short answers changed how the model scores short options. This was not
tested.

Both results come from one adapter, trained once on a GTX 1050 Ti with
`configs/qwen3.5-0.8b-lora.yaml`. The interval covers the choice of questions and not the
luck of a training run. Training took 34 seconds and this check 45 minutes. On the six
support questions this adapter gets 4 right, as many as the one trained on a CPU, with a
token F1 of 0.70 instead of 0.77.

## Running the tests yourself

```bash
pip install -r requirements-dev.txt
pytest -q -m "not integration"          # fast, no torch needed
mypy                                    # static types

pip install -r requirements.txt
pytest -q --cov=finetune                # everything, with coverage
```

## Known limits

* `infer.py` and `evaluate.py` are tested end to end with a random model. That proves
  the plumbing works but says nothing about answer quality. Quality comes from the
  real run above.
* 4 bit QLoRA could not be tested here because it needs an NVIDIA GPU on Linux. The
  code path is guarded and fails with a clear message on other hardware.
* Six test examples cannot measure quality. The run above goes from 1 to 3 right answers,
  and two equally good models would show that much half of the time (p = 0.50). Use
  `finetune.public_data` to test on 3,080 questions.
