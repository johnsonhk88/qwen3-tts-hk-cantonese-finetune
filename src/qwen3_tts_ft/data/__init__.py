"""Data preparation helpers. Heavy imports (TTSDataset) are lazy."""

from __future__ import annotations

from typing import Any

__all__ = ["TTSDataset", "check_samples"]


def __getattr__(name: str) -> Any:
    if name == "TTSDataset":
        from qwen3_tts_ft.data.dataset import TTSDataset

        return TTSDataset
    if name == "check_samples":
        from qwen3_tts_ft.data.duration import check_samples

        return check_samples
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
