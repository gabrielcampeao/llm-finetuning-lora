# Contributing

Thanks for taking the time to improve this project.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pre-commit install
```

## Before opening a pull request

```bash
make check       # lint, types, dataset check and unit tests (seconds)
make test-all    # adds the end to end tests (about a minute on CPU)
```

## Guidelines

* **Write the test first.** Every bug fix comes with a test that fails before the fix.
  See `docs/TESTING.md` for examples.
* **Explain the why.** A non obvious decision gets a short entry in `docs/DESIGN.md`.
* **Keep training data honest.** New test examples must not overlap with training
  data. The dataset check enforces this.
* **Pin what you depend on.** New libraries get both a lower and an upper version bound.
* Use [Conventional Commits](https://www.conventionalcommits.org/) for commit messages.
