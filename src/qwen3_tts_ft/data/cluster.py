"""Cluster stage CLI."""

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


def run_cluster(cfg: dict) -> None:
    from qwen3_tts_ft.data.speakers import cluster_speakers

    root = Path(cfg.get("_project_root") or project_root())
    audio_dir = resolve_path(cfg_get(cfg, "data", "audio_dir"), root)
    parquet_path = resolve_path(cfg_get(cfg, "data", "parquet_path"), root)
    output_jsonl = resolve_path(cfg_get(cfg, "data", "raw_jsonl"), root)
    pretrained_dir = resolve_path(
        cfg_get(cfg, "data", "cluster", "pretrained_dir", default="Dataset-Cantonese-Training/pretrained_models/spkrec-ecapa-voxceleb"),
        root,
    )
    device = cfg_get(cfg, "data", "device", default=None)
    threshold = float(cfg_get(cfg, "data", "cluster", "distance_threshold", default=0.30))

    cluster_speakers(
        audio_dir=audio_dir,
        parquet_path=parquet_path,
        output_jsonl=output_jsonl,
        pretrained_dir=pretrained_dir,
        device=device,
        distance_threshold=threshold,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cluster speakers and write train_raw.jsonl")
    add_config_argument(parser)
    parser.add_argument("--audio_dir", type=str, default=None)
    parser.add_argument("--parquet_path", type=str, default=None)
    parser.add_argument("--output_jsonl", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    cfg = apply_cli_overrides(
        cfg,
        {
            "data.audio_dir": args.audio_dir,
            "data.parquet_path": args.parquet_path,
            "data.raw_jsonl": args.output_jsonl,
            "data.device": args.device,
        },
    )
    run_cluster(cfg)


if __name__ == "__main__":
    main()
