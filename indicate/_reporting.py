"""Opt-in GitHub Issue crash reporting for ``indicate`` via ``pratfall``."""

from __future__ import annotations

from pratfall import Reporter

from .engine import BackendsUnavailableError
from .languages import UnknownLanguageError, UnsupportedPairError

reporter = Reporter(
    "in-rolls/indicate",
    "indicate",
    deps=(
        "torch",
        "numpy",
        "safetensors",
        "huggingface-hub",
        "litellm",
        "click",
        "batchlane",
    ),
    ignore_exceptions=(
        KeyboardInterrupt,
        ValueError,
        TypeError,
        KeyError,
        FileNotFoundError,
        UnsupportedPairError,
        UnknownLanguageError,
        BackendsUnavailableError,
    ),
    only_internal_frames=True,
)
