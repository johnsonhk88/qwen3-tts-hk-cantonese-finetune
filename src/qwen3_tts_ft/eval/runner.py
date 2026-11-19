"""Evaluate a fine-tuned checkpoint: WER/CER, speaker similarity, UTMOS."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
import torchaudio
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
from tqdm.auto import tqdm

from qwen3_tts_ft.config import cfg_get, project_root, resolve_path
from qwen3_tts_ft.data.io import load_jsonl
from qwen3_tts_ft.eval.metrics import get_asr_pipeline, get_speaker_encoder, get_utmos_model
from qwen3_tts_ft.eval.wer_cer import clean_reference_text, compute_wer_cer
from qwen3_tts_ft.tracking.mlflow_utils import log_artifact_dir, log_metrics, setup_mlflow, start_run


def evaluate_checkpoint(
    checkpoint_dir,
    test_jsonl,
    speaker_name,
    output_dir,
    language="chinese",
    max_samples=None,
    skip_speaker_sim=False,
    skip_utmos=False,
    data_root=None,
    speaker_savedir="pretrained_models/spkrec-ecapa-voxceleb",
):
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading fine-tuned model from: {checkpoint_dir}")
    model = Qwen3TTSModel.from_pretrained(
        checkpoint_dir,
        dtype=torch.bfloat16,
        device_map="cuda:0" if torch.cuda.is_available() else None,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    test_data = load_jsonl(test_jsonl, data_root=Path(data_root) if data_root else None)
    if max_samples:
        test_data = test_data[:max_samples]
    print(f"✅ Loaded {len(test_data)} test samples (new format with ref_audio)")

    asr = get_asr_pipeline()
    spk_enc = get_speaker_encoder(speaker_savedir) if not skip_speaker_sim else None
    utmos = get_utmos_model() if not skip_utmos else None

    print("✅ All models ready!")
    print("🚀 Starting evaluation with MANUAL WER/CER (custom tokenizer for code-mixing)...\n")

    results = []
    total_cer = total_wer = total_sim = total_utmos = 0.0
    sim_available = not skip_speaker_sim
    utmos_available = utmos is not None

    for i, sample in tqdm(enumerate(test_data), total=len(test_data), desc="Generating & Evaluating", unit="sample"):
        text = sample["text"]
        ref_audio_path = sample["ref_audio"]
        sample_speaker = sample.get("speaker_id") or sample.get("speaker_name") or speaker_name

        wavs, sr = model.generate_custom_voice(
            text=text,
            language=language,
            speaker=sample_speaker,
            max_new_tokens=2048,
        )
        gen_wav = wavs[0].cpu().numpy() if torch.is_tensor(wavs[0]) else wavs[0]

        gen_path = os.path.join(output_dir, f"sample_{i:03d}.wav")
        sf.write(gen_path, gen_wav, sr)

        gen_wav_16k = torchaudio.functional.resample(
            torch.from_numpy(gen_wav).float().unsqueeze(0),
            orig_freq=sr,
            new_freq=16000,
        ).squeeze(0).numpy()
        transcription = asr(
            {"array": gen_wav_16k, "sampling_rate": 16000},
            return_timestamps=True,
            generate_kwargs={"language": "yue", "task": "transcribe"},
        )["text"]
        pred_text = transcription.strip()
        ref_text = clean_reference_text(text)
        scores = compute_wer_cer(ref_text, pred_text)
        cer, wer = scores["cer"], scores["wer"]

        if spk_enc is not None:
            try:
                audio_data, orig_sr = sf.read(ref_audio_path)
                _ = orig_sr
                if len(audio_data.shape) == 1:
                    audio_data = audio_data[None, :]
                ref_sig = torch.from_numpy(audio_data).float().to(spk_enc.device)
                ref_emb = spk_enc.encode_batch(ref_sig)

                gen_sig = torch.from_numpy(gen_wav).unsqueeze(0).float().to(spk_enc.device)
                gen_emb = spk_enc.encode_batch(gen_sig)

                sim = torch.nn.functional.cosine_similarity(ref_emb.mean(1), gen_emb.mean(1)).item()
            except Exception as exc:  # noqa: BLE001
                print(f"⚠️ Speaker sim failed for sample {i}: {exc}")
                sim = 0.0
        else:
            sim = 0.0
            sim_available = False

        if utmos is not None:
            waveform_16k = torchaudio.functional.resample(
                torch.from_numpy(gen_wav).unsqueeze(0), orig_freq=sr, new_freq=16000
            )
            utmos_score = utmos(waveform_16k, 16000).item()
        else:
            utmos_score = 0.0

        results.append({
            "index": i,
            "text": text,
            "ref_text": ref_text,
            "pred_text": pred_text,
            "ref_audio": ref_audio_path,
            "gen_audio": gen_path,
            "speaker": sample_speaker,
            "cer": round(cer, 4),
            "wer": round(wer, 4),
            "speaker_sim": round(sim, 4) if spk_enc else "N/A",
            "utmos": round(utmos_score, 3) if utmos_available else "N/A",
            "ref_words_array": ", ".join(scores["ref_tokens"]),
            "pred_words_array": ", ".join(scores["pred_tokens"]),
            "ref_words": scores["ref_words"],
            "wer_substitutions": scores["wer_sub"],
            "wer_deletions": scores["wer_del"],
            "wer_insertions": scores["wer_ins"],
            "wer_errors_(S+D+I)": scores["wer_errors"],
            "ref_chars_array": scores["ref_chars_array"],
            "pred_chars_array": scores["pred_chars_array"],
            "ref_chars": scores["ref_chars"],
            "cer_substitutions": scores["cer_sub"],
            "cer_deletions": scores["cer_del"],
            "cer_insertions": scores["cer_ins"],
            "cer_errors_(S+D+I)": scores["cer_errors"],
        })

        total_cer += cer
        total_wer += wer
        total_sim += sim
        total_utmos += utmos_score

    n = len(results)
    avg_cer = total_cer / n if n > 0 else 0
    avg_wer = total_wer / n if n > 0 else 0
    avg_sim = total_sim / n if sim_available else "N/A"
    avg_utmos = total_utmos / n if utmos_available else "N/A"

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, "results.csv"), index=False, encoding="utf-8")

    summary = {
        "checkpoint": checkpoint_dir,
        "test_samples": n,
        "avg_cer": round(avg_cer, 4),
        "avg_wer": round(avg_wer, 4),
        "avg_speaker_similarity": avg_sim,
        "avg_utmos": avg_utmos,
        "language": language,
        "speaker_name": speaker_name,
        "asr_model": "whisper-large-v3-turbo",
        "calculation_method": "manual_jiwer_code_mixing",
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("✅ EVALUATION COMPLETE — MANUAL WER/CER with custom tokenizer")
    print("=" * 80)
    print(f"Checkpoint       : {checkpoint_dir}")
    print(f"Test samples     : {n}")
    print(f"Avg CER          : {avg_cer:.4f}  (lower = better)")
    print(f"Avg WER          : {avg_wer:.4f}  (lower = better) ← accurate for Cantonese+English code-mixing")
    print(f"Avg Speaker SIM  : {avg_sim}  (higher = better)")
    print(f"Avg UTMOS        : {avg_utmos}  (higher = better)")
    print(f"Results saved to : {output_dir}/")
    print("=" * 80)
    return summary


def run_evaluate(cfg: dict) -> dict:
    root = Path(cfg.get("_project_root") or project_root())
    checkpoint = resolve_path(cfg_get(cfg, "eval", "checkpoint_dir"), root)
    test_jsonl = resolve_path(cfg_get(cfg, "eval", "test_jsonl") or cfg_get(cfg, "data", "eval_jsonl"), root)
    output_dir = resolve_path(cfg_get(cfg, "eval", "output_dir"), root)
    data_root = resolve_path(cfg_get(cfg, "data", "root", default="Dataset-Cantonese-Training"), root)
    speaker_name = (
        cfg_get(cfg, "eval", "speaker_name")
        or cfg_get(cfg, "data", "speaker_name")
        or "hk_cantonese_speaker"
    )
    language = cfg_get(cfg, "eval", "language", default="chinese")
    max_samples = cfg_get(cfg, "eval", "max_samples", default=None)
    skip_sim = bool(cfg_get(cfg, "eval", "skip_speaker_sim", default=False))
    skip_utmos = bool(cfg_get(cfg, "eval", "skip_utmos", default=False))
    savedir = str(resolve_path(
        cfg_get(cfg, "data", "cluster", "pretrained_dir", default="Dataset-Cantonese-Training/pretrained_models/spkrec-ecapa-voxceleb"),
        root,
    ))

    if checkpoint is None:
        raise SystemExit("eval.checkpoint_dir is required")
    if test_jsonl is None:
        raise SystemExit("eval.test_jsonl / data.eval_jsonl is required")

    setup_mlflow(cfg, cfg_get(cfg, "run", "experiment", default="Qwen3-TTS-LoRA-Finetune"))
    with start_run(f"eval-{Path(checkpoint).name}", {"checkpoint": str(checkpoint), "test_jsonl": str(test_jsonl)}):
        summary = evaluate_checkpoint(
            str(checkpoint),
            str(test_jsonl),
            speaker_name,
            str(output_dir or "evaluation_results"),
            language=language,
            max_samples=max_samples,
            skip_speaker_sim=skip_sim,
            skip_utmos=skip_utmos,
            data_root=data_root,
            speaker_savedir=savedir,
        )
        metrics = {k: v for k, v in summary.items() if isinstance(v, (int, float))}
        log_metrics(metrics)
        if output_dir:
            log_artifact_dir(output_dir, artifact_path="evaluation")
    return summary
