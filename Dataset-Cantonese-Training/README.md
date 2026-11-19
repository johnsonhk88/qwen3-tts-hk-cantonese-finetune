# Dataset, models, and checkpoints

**Data only.** No training Python in this folder.

| Lives here | Lives elsewhere |
|---|---|
| wavs, JSONL, downloaded models, checkpoints | code: `../src/qwen3_tts_ft/` |
| | runner: `../scripts/run.sh` |
| | configs: `../configs/experiments/` |

Run from the **repo root**. Full walkthrough: **[../readme.md](../readme.md)**.

```bash
cd ..
./scripts/run.sh prepare  --config configs/experiments/lora_single.yaml
./scripts/run.sh train    --config configs/experiments/lora_single.yaml
./scripts/run.sh evaluate --config configs/experiments/lora_single.yaml
```

---

## JSONL (`train_raw.jsonl`)

One JSON object per line. Paths are relative to **this folder**.

Required: `audio`, `text`, `ref_audio`.  
Multi-speaker also requires `speaker_id`.

```jsonl
{"audio":"audio/utt0001.wav","text":"喂，你食咗飯未呀？","ref_audio":"audio/ref.wav"}
```

```jsonl
{"audio":"audio/40.wav","text":"喂，你食咗飯未呀？","ref_audio":"audio/40.wav","speaker_id":"spk_115"}
```

- Single-speaker: same `ref_audio` on every line.
- Multi-speaker: one `ref_audio` per `speaker_id` (`./scripts/run.sh cluster` can write this).

`prepare` keeps 5–30s clips, adds `audio_codes` / `duration_sec`, and writes `train_prepared_audio_lengths.csv`.

---

## What you will see here

| Path | Role |
|---|---|
| `audio/` | Training and reference wavs |
| `train_raw.jsonl` | Raw labels |
| `train_prepared.jsonl` / `eval_prepared.jsonl` | After prepare (gitignored) |
| `Qwen3-TTS-12Hz-0.6B-Base/` | Base TTS |
| `Qwen3-TTS-Tokenizer-12Hz/` | Tokenizer |
| `output_hk_cantonese_lora/final_merged/` | Single-speaker LoRA (inference) |
| `output_hk_cantonese_multi_lora/final_merged/` | Multi-speaker LoRA |
| `output_hk_cantonese/checkpoint-epoch-*` | Full fine-tune |
| `evaluation_results*/` | Eval CSV, wavs, `summary.json` |

Download models **in this directory**:

```bash
huggingface-cli download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir Qwen3-TTS-12Hz-0.6B-Base
huggingface-cli download Qwen/Qwen3-TTS-Tokenizer-12Hz --local-dir Qwen3-TTS-Tokenizer-12Hz
```

Optional corpus from repo root: `./scripts/download-dataset.sh`
