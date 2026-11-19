"""Train stage CLI: python -m qwen3_tts_ft.train --config configs/experiments/lora_single.yaml"""

from __future__ import annotations

import argparse

from qwen3_tts_ft.config import add_config_argument, apply_cli_overrides, load_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3-TTS (LoRA or full) with MLflow")
    add_config_argument(parser)
    parser.add_argument("--init_model_path", type=str, default=None)
    parser.add_argument("--output_model_path", type=str, default=None)
    parser.add_argument("--train_jsonl", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--speaker_name", type=str, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--lora_rank", type=int, default=None)
    parser.add_argument("--lora_alpha", type=int, default=None)
    parser.add_argument("--warmup_ratio", type=float, default=None)
    parser.add_argument("--attn_implementation", type=str, default=None, choices=["sdpa", "flash_attention_2", "eager"])
    parser.add_argument("--mlflow_tracking_uri", type=str, default=None)
    parser.add_argument("--method", type=str, default=None, choices=["lora", "full"])
    parser.add_argument("--speaker_mode", type=str, default=None, choices=["single", "multi"])
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    from qwen3_tts_ft.train.loop import run_training

    cfg = apply_cli_overrides(
        cfg,
        {
            "model.init_model_path": args.init_model_path,
            "model.output_dir": args.output_model_path,
            "data.train_jsonl": args.train_jsonl,
            "data.speaker_name": args.speaker_name,
            "data.speaker_mode": args.speaker_mode,
            "train.batch_size": args.batch_size,
            "train.lr": args.lr,
            "train.num_epochs": args.num_epochs,
            "train.gradient_accumulation_steps": args.gradient_accumulation_steps,
            "train.lora_rank": args.lora_rank,
            "train.lora_alpha": args.lora_alpha,
            "train.warmup_ratio": args.warmup_ratio,
            "train.attn_implementation": args.attn_implementation,
            "train.method": args.method,
            "run.tracking_uri": args.mlflow_tracking_uri,
        },
    )
    run_training(cfg)


if __name__ == "__main__":
    main()
