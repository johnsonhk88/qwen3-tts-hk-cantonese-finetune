"""Tokenizer encode of training audio into audio_codes."""

from __future__ import annotations

from typing import Any


def encode_audio_codes(
    samples: list[dict[str, Any]],
    tokenizer,
    batch_size: int = 4,
    speaker_name: str | None = None,
) -> list[dict[str, Any]]:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    encoded: list[dict[str, Any]] = []
    batch_lines: list[dict[str, Any]] = []
    batch_audios: list[str] = []

    def _flush() -> None:
        if not batch_audios:
            return
        enc_res = tokenizer.encode(batch_audios)
        for code, sample in zip(enc_res.audio_codes, batch_lines):
            sample["audio_codes"] = code.cpu().tolist()
            if speaker_name:
                sample["speaker_name"] = speaker_name
            encoded.append(sample)
        batch_lines.clear()
        batch_audios.clear()

    for line in samples:
        sample = line.copy()
        batch_lines.append(sample)
        batch_audios.append(line["audio"])
        if len(batch_lines) >= batch_size:
            _flush()
    _flush()
    return encoded
