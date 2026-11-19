"""Lazy-loaded eval models: Whisper ASR, ECAPA speaker encoder, UTMOS."""

from __future__ import annotations

import torch

_asr_pipeline = None
_speaker_encoder = None
_utmos_model = None


def get_asr_pipeline():
    global _asr_pipeline
    if _asr_pipeline is None:
        from transformers import pipeline

        print("🔄 Loading Whisper-large-v3-turbo (excellent for HK Cantonese)...")
        _asr_pipeline = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-large-v3-turbo",
            device="cuda" if torch.cuda.is_available() else "cpu",
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
    return _asr_pipeline


def get_speaker_encoder(savedir: str = "pretrained_models/spkrec-ecapa-voxceleb"):
    global _speaker_encoder
    if _speaker_encoder is None:
        try:
            import torchaudio

            if not hasattr(torchaudio, "list_audio_backends"):
                torchaudio.list_audio_backends = lambda: ["soundfile"]

            print("🔄 Loading ECAPA-TDNN speaker encoder...")
            from speechbrain.pretrained import EncoderClassifier

            _speaker_encoder = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=savedir,
                run_opts={"device": "cuda:0" if torch.cuda.is_available() else "cpu"},
            )
            print("✅ Speaker encoder loaded!")
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️ Speaker similarity skipped: {exc}")
            return None
    return _speaker_encoder


def get_utmos_model():
    global _utmos_model
    if _utmos_model is None:
        print("🔄 Loading UTMOS (first time only, may take 20-60s)...")
        try:
            _utmos_model = torch.hub.load("tarepan/SpeechMOS", "utmos22_strong", trust_repo=True)
            print("✅ UTMOS loaded!")
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️ UTMOS failed: {exc}")
            return None
    return _utmos_model
