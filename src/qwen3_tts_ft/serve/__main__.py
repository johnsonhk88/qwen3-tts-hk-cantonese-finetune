"""Serve stage CLI: python -m qwen3_tts_ft.serve --config configs/experiments/lora_single.yaml"""

from __future__ import annotations

import argparse

from qwen3_tts_ft.config import add_config_argument, apply_cli_overrides, cfg_get, load_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve Gradio UI or run CLI voice clone")
    add_config_argument(parser)
    parser.add_argument("--mode", type=str, default=None, choices=["app", "app_adv", "clone"])
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--reference_audio", type=str, default=None)
    parser.add_argument("--generate_text", type=str, nargs="+", default=None)
    parser.add_argument("--qwen3_asr_model", type=str, default=None)
    parser.add_argument("--qwen3_tts_model", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--language", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--repetition_penalty", type=float, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--no-flash-attn", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    cfg = apply_cli_overrides(
        cfg,
        {
            "serve.mode": args.mode,
            "serve.host": args.host,
            "serve.port": args.port,
            "serve.asr_model": args.qwen3_asr_model,
            "serve.tts_model": args.qwen3_tts_model,
        },
    )
    mode = cfg_get(cfg, "serve", "mode", default="app")

    if mode == "clone":
        from qwen3_tts_ft.serve.clone import run_clone_cli

        if args.qwen3_asr_model is None:
            args.qwen3_asr_model = cfg_get(cfg, "serve", "asr_model", default="./Qwen3-ASR-0.6B")
        if args.qwen3_tts_model is None:
            args.qwen3_tts_model = cfg_get(cfg, "serve", "tts_model", default="./Qwen3-TTS-12Hz-0.6B-Base")
        if args.output_path is None:
            args.output_path = "cloned_voice.wav"
        args.no_flash_attn = args.no_flash_attn or bool(cfg_get(cfg, "serve", "no_flash_attn", default=False))
        if not args.reference_audio or not args.generate_text:
            raise SystemExit("clone mode requires --reference_audio and --generate_text")
        run_clone_cli(args)
        return

    from qwen3_tts_ft.serve.app import launch_demo

    launch_demo(
        mode=mode,
        host=cfg_get(cfg, "serve", "host", default="0.0.0.0"),
        port=int(cfg_get(cfg, "serve", "port", default=7860)),
        asr_model=str(cfg_get(cfg, "serve", "asr_model", default="Dataset-Cantonese-Training/Qwen3-ASR-0.6B")),
        tts_model=str(cfg_get(cfg, "serve", "tts_model", default="Dataset-Cantonese-Training/Qwen3-TTS-12Hz-0.6B-Base")),
    )


if __name__ == "__main__":
    main()
