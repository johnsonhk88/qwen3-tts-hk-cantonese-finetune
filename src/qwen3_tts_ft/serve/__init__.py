"""Serving helpers. Heavy model imports are lazy."""

from __future__ import annotations

from typing import Any

__all__ = ["voice_clone", "qwen3_voice_clone"]


def __getattr__(name: str) -> Any:
    if name in {"voice_clone", "qwen3_voice_clone"}:
        from qwen3_tts_ft.serve.clone import qwen3_voice_clone, voice_clone

        return voice_clone if name == "voice_clone" else qwen3_voice_clone
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
