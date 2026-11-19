"""JSONL load/save and media path resolution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from qwen3_tts_ft.config import resolve_media_path


def load_jsonl(path: str | Path, data_root: Path | None = None) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            sample = json.loads(line)
            if data_root is not None:
                for key in ("audio", "ref_audio"):
                    value = sample.get(key)
                    if isinstance(value, str) and value:
                        sample[key] = resolve_media_path(value, data_root)
            samples.append(sample)
    return samples


def save_jsonl(path: str | Path, samples: Iterable[dict[str, Any]]) -> int:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with dest.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
            count += 1
    return count
