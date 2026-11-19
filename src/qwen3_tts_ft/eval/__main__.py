"""Evaluate stage CLI: python -m qwen3_tts_ft.eval --config configs/experiments/lora_single.yaml"""

from __future__ import annotations

import argparse

from qwen3_tts_ft.config import add_config_argument, apply_cli_overrides, load_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Qwen3-TTS checkpoint")
    add_config_argument(parser)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--test_jsonl", type=str, default=None)
    parser.add_argument("--speaker_name", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--language", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--skip_speaker_sim", action="store_true")
    parser.add_argument("--skip_utmos", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    overrides = {
        "eval.checkpoint_dir": args.checkpoint_dir,
        "eval.test_jsonl": args.test_jsonl,
        "eval.speaker_name": args.speaker_name,
        "eval.output_dir": args.output_dir,
        "eval.language": args.language,
        "eval.max_samples": args.max_samples,
    }
    if args.skip_speaker_sim:
        overrides["eval.skip_speaker_sim"] = True
    if args.skip_utmos:
        overrides["eval.skip_utmos"] = True
    from qwen3_tts_ft.eval.runner import run_evaluate

    cfg = apply_cli_overrides(cfg, overrides)
    run_evaluate(cfg)


if __name__ == "__main__":
    main()
