"""Prepare stage: duration filter, optional split, audio_codes encode."""

from __future__ import annotations

import argparse
from pathlib import Path

from qwen3_tts_ft.config import (
    add_config_argument,
    apply_cli_overrides,
    cfg_get,
    load_config,
    project_root,
    resolve_path,
)
from qwen3_tts_ft.data.io import load_jsonl, save_jsonl
from qwen3_tts_ft.data.split import attach_speaker_name, split_train_eval


def prepare_datasets(cfg: dict) -> None:
    from qwen_tts import Qwen3TTSTokenizer

    from qwen3_tts_ft.data.duration import (
        assign_split,
        check_samples,
        print_duration_summary,
        save_duration_report,
    )
    from qwen3_tts_ft.data.tokenize import encode_audio_codes
    root = Path(cfg.get("_project_root") or project_root())
    data_root = resolve_path(cfg_get(cfg, "data", "root", default="Dataset-Cantonese-Training"), root)
    input_jsonl = resolve_path(cfg_get(cfg, "data", "raw_jsonl"), root)
    output_train = resolve_path(cfg_get(cfg, "data", "train_jsonl"), root)
    output_eval = resolve_path(cfg_get(cfg, "data", "eval_jsonl"), root)
    tokenizer_path = resolve_path(cfg_get(cfg, "data", "tokenizer_path"), root)
    duration_report = resolve_path(cfg_get(cfg, "data", "duration_report"), root)

    min_duration = float(cfg_get(cfg, "data", "min_duration", default=5.0))
    max_duration = float(cfg_get(cfg, "data", "max_duration", default=30.0))
    eval_ratio = float(cfg_get(cfg, "data", "eval_ratio", default=0.1))
    seed = int(cfg_get(cfg, "data", "seed", default=42))
    speaker_mode = cfg_get(cfg, "data", "speaker_mode", default="single")
    speaker_name = cfg_get(cfg, "data", "speaker_name", default=None)
    if speaker_mode == "multi":
        speaker_name = None
    batch_size = int(cfg_get(cfg, "data", "batch_size", default=4))
    device = cfg_get(cfg, "data", "device", default="cuda:0")
    strict = bool(cfg_get(cfg, "data", "strict", default=False))
    write_eval = bool(cfg_get(cfg, "data", "write_eval", default=True))

    if input_jsonl is None or not input_jsonl.exists():
        raise SystemExit(f"Input JSONL not found: {input_jsonl}")
    if output_train is None:
        raise SystemExit("data.train_jsonl is required")
    if batch_size < 1:
        raise SystemExit("--batch_size / data.batch_size must be >= 1")

    print(f"Loading raw data from: {input_jsonl}")
    total_lines = load_jsonl(input_jsonl, data_root=data_root)
    print(f"Total samples: {len(total_lines)}")

    kept_lines, duration_df = check_samples(
        total_lines,
        min_duration=min_duration,
        max_duration=max_duration,
    )
    print_duration_summary(duration_df, min_duration, max_duration)

    rejected_n = int((duration_df["status"] != "kept").sum())
    if strict and rejected_n > 0:
        raise SystemExit(f"--strict: rejected {rejected_n} samples outside [{min_duration}, {max_duration}]s")
    if not kept_lines:
        raise SystemExit("No samples left after duration filter. Relax min/max duration or fix audio paths.")

    if write_eval and output_eval and eval_ratio > 0:
        train_data, eval_data = split_train_eval(kept_lines, eval_ratio=eval_ratio, seed=seed)
    else:
        train_data, eval_data = kept_lines, []

    duration_df = assign_split(duration_df, train_data, eval_data)
    if duration_report is None:
        duration_report = output_train.with_name(output_train.stem + "_audio_lengths.csv")
    save_duration_report(duration_df, str(duration_report))
    print(f"Train samples: {len(train_data)} | Eval samples: {len(eval_data)}")

    tokenizer = Qwen3TTSTokenizer.from_pretrained(
        str(tokenizer_path) if tokenizer_path else "Qwen/Qwen3-TTS-Tokenizer-12Hz",
        device_map=device,
    )
    print(f"Encoding audio_codes for TRAINING dataset (batch_size={batch_size})...")
    train_encoded = encode_audio_codes(
        train_data,
        tokenizer,
        batch_size=batch_size,
        speaker_name=speaker_name,
    )
    n_train = save_jsonl(output_train, train_encoded)
    print(f"✅ Training dataset saved: {output_train} ({n_train} samples)")

    if write_eval and output_eval:
        eval_lines = attach_speaker_name(eval_data, speaker_name)
        n_eval = save_jsonl(output_eval, eval_lines)
        print(f"✅ Evaluation dataset saved: {output_eval} ({n_eval} samples)")

    print("\n🎉 All datasets prepared successfully!")
    print(f"   → Use --train_jsonl {output_train}")
    print(f"   → Use --val_jsonl or --test_jsonl {output_eval or 'N/A'}")
    print(f"   → Duration report: {duration_report}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare train/eval JSONL for Qwen3-TTS")
    add_config_argument(parser)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--tokenizer_model_path", type=str, default=None)
    parser.add_argument("--input_jsonl", type=str, default=None)
    parser.add_argument("--output_jsonl", type=str, default=None, help="Train-only output (no eval split)")
    parser.add_argument("--output_train_jsonl", type=str, default=None)
    parser.add_argument("--output_eval_jsonl", type=str, default=None)
    parser.add_argument("--eval_ratio", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--speaker_name", type=str, default=None)
    parser.add_argument("--min_duration", type=float, default=None)
    parser.add_argument("--max_duration", type=float, default=None)
    parser.add_argument("--duration_report", type=str, default=None)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    train_jsonl = args.output_train_jsonl or args.output_jsonl
    write_eval = args.output_jsonl is None
    if args.output_jsonl and args.output_eval_jsonl is None:
        write_eval = False

    overrides = {
        "data.device": args.device,
        "data.tokenizer_path": args.tokenizer_model_path,
        "data.raw_jsonl": args.input_jsonl,
        "data.train_jsonl": train_jsonl,
        "data.eval_jsonl": args.output_eval_jsonl,
        "data.eval_ratio": args.eval_ratio,
        "data.seed": args.seed,
        "data.speaker_name": args.speaker_name,
        "data.min_duration": args.min_duration,
        "data.max_duration": args.max_duration,
        "data.duration_report": args.duration_report,
        "data.batch_size": args.batch_size,
        "data.write_eval": write_eval,
    }
    if args.strict:
        overrides["data.strict"] = True
    cfg = apply_cli_overrides(cfg, overrides)
    prepare_datasets(cfg)


if __name__ == "__main__":
    main()
