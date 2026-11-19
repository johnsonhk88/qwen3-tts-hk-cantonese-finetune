"""Voice-clone generation used by Gradio and CLI."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from qwen3_tts_ft.serve.models import get_asr_model, get_tts_model, normalize_language


def voice_clone(
    reference_audio_path: str,
    generate_text: str,
    qwen3_asr_model: str,
    qwen3_tts_model: str,
    language: str | None,
    temperature: float,
    top_p: float,
    no_flash_attn: bool,
):
    if not reference_audio_path or not generate_text.strip():
        return None, "❌ Please upload a reference audio and enter text."

    device = "cuda" if torch.cuda.is_available() else "cpu"
    asr_model = get_asr_model(qwen3_asr_model, device)
    tts_model = get_tts_model(qwen3_tts_model, device, no_flash_attn)

    print("🔊 Transcribing reference audio with Qwen3-ASR...")
    results = asr_model.transcribe(reference_audio_path, language=None)
    ref_text = results[0].text.strip()
    detected_lang = results[0].language or "chinese"

    if not language:
        language = normalize_language(detected_lang)
    else:
        language = normalize_language(language)

    print(f"✅ Ref text: {ref_text[:120]}... | Final language for TTS: {language}")
    print("🎙️ Generating cloned voice with Qwen3-TTS...")
    generate_kwargs = {}
    if temperature is not None and 0.1 <= temperature <= 1.2:
        generate_kwargs["temperature"] = temperature
    if top_p is not None and 0.1 <= top_p <= 1.0:
        generate_kwargs["top_p"] = top_p

    wavs, sr = tts_model.generate_voice_clone(
        text=[generate_text],
        language=language,
        ref_audio=reference_audio_path,
        ref_text=ref_text,
        **generate_kwargs,
    )

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, wavs[0], sr)
        output_path = tmp.name

    return output_path, f"✅ Success!\nAuto-detected ref text: {ref_text[:150]}..."


def voice_clone_instruct(
    reference_audio_path: str,
    instructions: str,
    texts: str,
    qwen3_asr_model: str,
    qwen3_tts_model: str,
    language: str | None,
    temperature: float,
    top_p: float,
    no_flash_attn: bool,
):
    if not reference_audio_path:
        return None, "❌ 請上傳參考音頻。"
    if not instructions.strip() or not texts.strip():
        return None, "❌ 請輸入 Style Instruction 同 Dialog Text。"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    asr_model = get_asr_model(qwen3_asr_model, device)
    tts_model = get_tts_model(qwen3_tts_model, device, no_flash_attn)

    print("🔊 Transcribing reference audio with Qwen3-ASR...")
    results = asr_model.transcribe(reference_audio_path, language=None)
    ref_text = results[0].text.strip()
    detected_lang = results[0].language or "chinese"
    language = normalize_language(language or detected_lang)

    inst_lines = [line.strip() for line in instructions.split("\n") if line.strip()]
    text_lines = [line.strip() for line in texts.split("\n") if line.strip()]
    if len(inst_lines) != len(text_lines):
        return None, f"❌ Instruction 行數 ({len(inst_lines)}) 同 Text 行數 ({len(text_lines)}) 唔一樣！"

    generate_kwargs = {}
    if 0.1 <= temperature <= 1.2:
        generate_kwargs["temperature"] = temperature
    if 0.1 <= top_p <= 1.0:
        generate_kwargs["top_p"] = top_p

    all_wavs = []
    sr_final = None
    for i, (inst, txt) in enumerate(zip(inst_lines, text_lines)):
        print(f"   ├─ 第 {i+1}/{len(inst_lines)} 段 → Instruction: {inst[:40]}... | Text: {txt[:45]}...")
        wavs, sr = tts_model.generate_voice_clone(
            text=[txt],
            language=language,
            ref_audio=reference_audio_path,
            ref_text=ref_text,
            instruct=inst,
            **generate_kwargs,
        )
        all_wavs.append(wavs[0])
        if sr_final is None:
            sr_final = sr

    concatenated = np.concatenate(all_wavs, axis=0) if len(all_wavs) > 1 else all_wavs[0]
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, concatenated, sr_final)
        output_path = tmp.name
    total_seconds = len(concatenated) / sr_final
    return output_path, (
        f"✅ 成功！\n生成 {len(inst_lines)} 段對話\n總長度 ≈ {total_seconds:.1f} 秒\n已自動合併成單一WAV\n（已使用獨立 instruct）"
    )


def qwen3_voice_clone(
    reference_audio: str,
    generate_text: list,
    qwen3_asr_model: str = "Qwen/Qwen3-ASR-1.7B",
    qwen3_tts_model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    output_path: str = "cloned_voice.wav",
    language: str = None,
    device: str = None,
    no_flash_attn: bool = False,
    **generate_kwargs,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    asr_model = get_asr_model(qwen3_asr_model, device)
    tts_model = get_tts_model(qwen3_tts_model, device, no_flash_attn)

    print(f"🔊 Transcribing reference audio with {qwen3_asr_model}...")
    results = asr_model.transcribe(reference_audio, language=None)
    ref_text = results[0].text.strip()
    detected_lang = results[0].language or "English"
    if language is None:
        language = detected_lang

    print(f"✅ Auto-generated ref_text: {ref_text[:150]}{'...' if len(ref_text) > 150 else ''}")
    print(f"🎤 Language: {language}")
    print(f"🎙️ Cloning voice with {qwen3_tts_model}... (generation params: {generate_kwargs})")
    wavs, sr = tts_model.generate_voice_clone(
        text=generate_text,
        language=language,
        ref_audio=reference_audio,
        ref_text=ref_text,
        **generate_kwargs,
    )

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if len(wavs) == 1:
        sf.write(dest, wavs[0], sr)
        print(f"💾 Saved → {dest}")
    else:
        for i, wav in enumerate(wavs):
            sf.write(dest.with_stem(f"{dest.stem}_{i}"), wav, sr)
        print(f"💾 Saved {len(wavs)} files")
    return wavs, sr


def run_clone_cli(args) -> None:
    if not args.reference_audio.startswith(("http://", "https://")):
        if not os.path.exists(args.reference_audio):
            raise SystemExit(
                f"\n❌ ERROR: Reference audio file not found!\n"
                f"   Path: {args.reference_audio}\n"
                f"   Please use a real local file or a public URL.\n"
            )

    generate_kwargs = {}
    for key in ["temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens"]:
        value = getattr(args, key, None)
        if value is not None:
            generate_kwargs[key] = value

    qwen3_voice_clone(
        reference_audio=args.reference_audio,
        generate_text=args.generate_text,
        qwen3_asr_model=args.qwen3_asr_model,
        qwen3_tts_model=args.qwen3_tts_model,
        output_path=args.output_path,
        language=args.language,
        no_flash_attn=args.no_flash_attn,
        **generate_kwargs,
    )
    print("🎉 Voice cloning completed successfully!")
