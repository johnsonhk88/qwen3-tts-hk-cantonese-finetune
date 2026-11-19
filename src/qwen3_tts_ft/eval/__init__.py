"""Evaluation helpers. Heavy checkpoint runner import is lazy."""

from __future__ import annotations

from typing import Any

__all__ = ["evaluate_checkpoint"]


def __getattr__(name: str) -> Any:
    if name == "evaluate_checkpoint":
        from qwen3_tts_ft.eval.runner import evaluate_checkpoint

        return evaluate_checkpoint
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
