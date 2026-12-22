# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
* 95% intervals on every score and a paired test (McNemar) between models that answer the
  same questions
* `lora-public-data`: training files and the full 3,080 question test of Banking77,
  with `configs/smollm-banking77.yaml` to train on it
* Batched generation in `evaluate.py`, and several `--adapter` options in one run, tested
  against the base model and against each other
* `method: full` trains every weight instead of a LoRA adapter, and `lora.use_rslora` and
  `lora.use_dora` switch on two LoRA variants
* `training.group_by_length` makes batches of similar length, so less time goes to padding
* `lora-public-data --validation-per-intent` keeps validation messages apart from training,
  for choosing settings without looking at the test
* `scripts/compare_recipes.py` compares seven recipes on Banking77 with five seeds each.
  `docs/recipes_banking77.json` has the first two and the classifier without a language model
* `training.save_each_epoch: false` skips the checkpoint of every epoch, which for a model
  trained in full takes three times the size of the model

### Changed
* `benchmark.py` runs the whole test set unless `--limit` is given, compares the models
  question by question and prints the range of the change. The verdict `same` is now
  `unclear`, because a short run cannot show that nothing was lost
* The README and the testing report say what six questions can and cannot show
* The Banking77 result is the average of five trainings, 84.8% against 83.4% for the linear
  classifier. The single training reported before was a lucky one, with 2.6 points of gain
* The forgetting check of the Qwen3.5 adapter covers all 4,214 questions of ARC Easy and PIQA
  instead of 200

### Fixed
* GPUs that only imitate bf16, such as the GTX 10 series and the free Colab T4, now train
  in fp16. On a GTX 1050 Ti each step had been 41 % slower
* Training Qwen3.5 on a GPU no longer stops with `No module named 'triton'`. The faster
  layers that transformers downloads by default are off unless `USE_HUB_KERNELS=YES`
* A benchmark task with several answer filters was compared across different filters
* `lora-benchmark` refuses an adapter from the DPO stage. lm-eval would load it without the
  SFT adapter underneath and score a model nobody uses
* The minimum version of transformers is now 5.5. Versions before 5.2 do not have Qwen3.5,
  and before 5.5 the Gemma 4 preset could not load

## [0.7.0] 2026-12-03

### Added
* Installable package with `lora-*` console commands for every pipeline step
* `eval` optional dependency group for the benchmark harness
* Pipeline overview figure in the README
* Security policy (`SECURITY.md`)

### Changed
* CI runs unit tests on Python 3.10, 3.11 and 3.12, caches pip, cancels
  superseded runs and checks that the package builds

### Fixed
* Three quick start commands had a literal backslash n instead of a line
  continuation and failed when pasted into a shell

## [0.6.0] 2026-12-03

### Added
* DPO preference tuning stacked on the SFT adapter (`train_dpo.py`), with configs for
  SmolLM2 and Qwen3.5 and real runs on both
* Preference datasets (32 training pairs, 8 held out), in this project's format or
  OpenAI's DPO format
* `pref_eval.py`: raw, per token and implicit reward preference accuracy
* Stacked adapter loading (`stack.json`) in inference and evaluation
* Colab notebook for QLoRA and DPO on a free GPU, validated by tests
* Study guide section on DPO, 144 tests

### Fixed
* The raw log probability preference metric favored short answers and hid DPO's
  effect; length fair metrics added
* Roadmap checkboxes in the README rendered as plain text

## [0.5.0] 2026-12-03

### Added
* Presets for 9 current open models (`finetune/models.py`, `docs/MODELS.md`): Qwen3.5,
  Qwen3, SmolLM3, Phi-4 mini, Gemma 4, Llama 3.2, Mistral, SmolLM2, each checked
  against the real architecture
* Configs for Qwen3.5 0.8B, Qwen3 0.6B, SmolLM3 3B, Phi-4 mini and Gemma 4 E2B
* Forgetting check with EleutherAI lm-evaluation-harness (`finetune/benchmark.py`)
* Real training run and evaluation of Qwen3.5 0.8B
* New logo (light and dark), `docs/HARNESSES.md`, 116 tests

### Fixed
* Generation ignored the tokenizer's end token on models without a generation
  config (Qwen3.5), so answers ran on
* Classic target modules silently trained only 6 of 24 attention layers on Qwen3.5;
  training now stops when a target layer doesn't exist

## [0.4.0] 2026-12-03

### Added
* Chat format datasets (`messages`, optional `system`), the same shape used by the
  OpenAI fine tuning API and by Amazon Bedrock for Claude 3 Haiku
* `quality.py`: dataset report, duplicate detection and train/test leakage check
* `--test` and `--min-examples` options for the dataset CLI
* Early stopping with `early_stopping_patience` and `early_stopping_threshold`
* Property based tests (Hypothesis), CLI tests, chat format and early stopping
  integration tests: 82 tests in total, 92 % coverage
* Static type checking with mypy, a Makefile and pre-commit hooks
* `docs/INDUSTRY.md` comparing this pipeline with OpenAI and Anthropic practice

### Fixed
* The test set shared an example with the training set (leakage)
* Early stopping could never trigger on a slow plateau without a threshold

## [0.3.0] 2026-12-03

### Fixed
* 12 bugs found in the first full test pass, documented in `docs/TESTING.md`

### Added
* Study guide, figures from a real training run, held out test set, evaluation CLI

## [0.2.0] 2026-12-03

### Changed
* Project translated to English, design rationale documented

## [0.1.0] 2026-12-03

### Added
* First version: LoRA and QLoRA training, inference, sample dataset
