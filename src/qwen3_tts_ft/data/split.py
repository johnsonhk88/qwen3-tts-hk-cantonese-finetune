"""Train/eval split for prepared JSONL samples."""

from __future__ import annotations

import random
from typing import Any, TypeVar

T = TypeVar("T")


def split_train_eval(
    samples: list[T],
    eval_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[T], list[T]]:
    if eval_ratio <= 0 or not samples:
        return list(samples), []

    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) == 1:
        return shuffled, []

    split_idx = int(len(shuffled) * (1 - eval_ratio))
    split_idx = max(1, min(split_idx, len(shuffled) - 1))
    return shuffled[:split_idx], shuffled[split_idx:]


def attach_speaker_name(samples: list[dict[str, Any]], speaker_name: str | None) -> list[dict[str, Any]]:
    if not speaker_name:
        return samples
    out = []
    for sample in samples:
        copied = sample.copy()
        copied["speaker_name"] = speaker_name
        out.append(copied)
    return out
