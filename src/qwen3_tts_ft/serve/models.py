"""Shared ASR/TTS model cache for Gradio and CLI."""

from __future__ import annotations

import torch
from qwen_asr import Qwen3ASRModel
from qwen_tts import Qwen3TTSModel

_model_cache: dict = {}


def get_asr_model(asr_model_id: str, device: str | None = None):
    key = f"asr_{asr_model_id}_{device}"
    if key not in _model_cache:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🚀 Loading Qwen3-ASR: {asr_model_id} on {device}...")
        model = Qwen3ASRModel.from_pretrained(
            asr_model_id,
            dtype=torch.bfloat16 if "cuda" in device else torch.float32,
            device_map=device,
        )
        _model_cache[key] = model
    return _model_cache[key]


def get_tts_model(tts_model_id: str, device: str | None = None, no_flash_attn: bool = False):
    key = f"tts_{tts_model_id}_{device}_{no_flash_attn}"
    if key not in _model_cache:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        use_flash = False
        if "cuda" in device and not no_flash_attn:
            try:
                major, _ = torch.cuda.get_device_capability(0)
                if major >= 8:
                    use_flash = True
            except Exception:
                pass

        attn_impl = "flash_attention_2" if use_flash else None
        print(f"🚀 Loading Qwen3-TTS: {tts_model_id} on {device} → Flash Attn: {'ON' if use_flash else 'OFF'}")
        model = Qwen3TTSModel.from_pretrained(
            tts_model_id,
            dtype=torch.bfloat16 if "cuda" in device else torch.float32,
            device_map=device,
            attn_implementation=attn_impl,
        )
        _model_cache[key] = model
    return _model_cache[key]


def normalize_language(lang: str | None) -> str | None:
    """Qwen3-TTS only accepts lowercase 'chinese' (covers Cantonese too)."""
    if not lang:
        return None
    lang = str(lang).lower().strip()
    if lang in ["cantonese", "yue", "cantonese (china)"]:
        return "chinese"
    return lang
