import subprocess
import sys
from types import SimpleNamespace

import pytest

from finetune.config import TrainingSettings
from finetune.train import choose_precision, count_too_long, detect_precision, warmup_steps


@pytest.mark.parametrize(
    ("cuda", "bf16", "expected"),
    [(False, False, "fp32"), (True, False, "fp16"), (True, True, "bf16")],
)
def test_choose_precision(cuda, bf16, expected):
    assert choose_precision(cuda, bf16) == expected


def test_warmup_steps_rounds_up():
    t = TrainingSettings(epochs=3, batch_size=4, gradient_accumulation_steps=4, warmup_ratio=0.03)
    # 100 examples / 16 per step = 7 steps per epoch, 21 total, 3 % of 21 = 0.63 -> 1
    assert warmup_steps(100, t) == 1


def test_warmup_steps_zero_ratio():
    t = TrainingSettings(warmup_ratio=0.0)
    assert warmup_steps(100, t) == 0


class _FakeTokenizer:
    """One token per word: enough to test the length check without a real model."""

    def __call__(self, text):
        return {"input_ids": text.split()}


def test_count_too_long():
    short = {"instruction": "Hi", "input": "", "output": "ok"}
    long = {"instruction": "word " * 50, "input": "", "output": "ok"}
    assert count_too_long([short, long], _FakeTokenizer(), max_len=20) == 1


@pytest.mark.parametrize(
    ("cuda", "native", "expected"),
    [(False, False, "fp32"), (True, False, "fp16"), (True, True, "bf16")],
)
def test_emulated_bf16_is_not_used(monkeypatch, cuda, native, expected):
    """torch answers yes for emulated bf16 unless asked, and emulation is slower than fp16."""

    def is_bf16_supported(including_emulation=True):
        return native or (cuda and including_emulation)

    cuda_module = SimpleNamespace(is_available=lambda: cuda, is_bf16_supported=is_bf16_supported)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda_module))
    assert detect_precision() == expected


@pytest.mark.parametrize(("before", "after"), [(None, "NO"), ("YES", "YES")])
def test_hub_kernels_are_off_unless_asked_for(monkeypatch, before, after):
    monkeypatch.setenv("PYTHONPATH", "src")
    if before is None:
        monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    else:
        monkeypatch.setenv("USE_HUB_KERNELS", before)
    code = "import finetune, os; print(os.environ['USE_HUB_KERNELS'])"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == after
