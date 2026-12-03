.PHONY: install dev check lint type test test-all data train eval dpo pref figures clean

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt

lint:
	ruff check .
	ruff format --check .

type:
	mypy

data:
	PYTHONPATH=src python -m finetune.data data/support_sample.jsonl --test data/support_test.jsonl

test:
	pytest -q -m "not integration"

test-all:
	pytest -q --cov=finetune --cov-report=term-missing

check: lint type data test

train:
	PYTHONPATH=src python -m finetune.train --config configs/smollm-cpu.yaml

eval:
	PYTHONPATH=src python -m finetune.evaluate --base HuggingFaceTB/SmolLM2-135M --adapter outputs/smollm-support-lora --data data/support_test.jsonl --save docs/eval_results.json

dpo:
	PYTHONPATH=src python -m finetune.train_dpo --config configs/smollm-dpo.yaml

pref:
	PYTHONPATH=src python -m finetune.pref_eval --base HuggingFaceTB/SmolLM2-135M --adapter outputs/smollm-support-lora --adapter outputs/smollm-support-dpo --data data/support_preferences_test.jsonl --save docs/pref_results_smollm.json

figures:
	python scripts/make_figures.py outputs/smollm-support-lora/log_history.json docs/eval_results.json docs/images

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage
