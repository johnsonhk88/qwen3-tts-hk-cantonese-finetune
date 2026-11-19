"""Speaker clustering for multi-speaker JSONL."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import normalize
from tqdm import tqdm


def _patch_torchaudio() -> None:
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]


def _load_encoder(savedir: str, device: str):
    _patch_torchaudio()
    from speechbrain.pretrained import EncoderClassifier

    return EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=savedir,
        run_opts={"device": device},
    )


def list_numeric_wavs(audio_dir: Path) -> list[int]:
    indices: list[int] = []
    if not audio_dir.exists():
        return indices
    for name in audio_dir.iterdir():
        if name.suffix == ".wav" and name.stem.isdigit():
            indices.append(int(name.stem))
    return sorted(indices)


def cluster_speakers(
    audio_dir: str | Path,
    parquet_path: str | Path,
    output_jsonl: str | Path,
    pretrained_dir: str | Path,
    device: str | None = None,
    distance_threshold: float = 0.30,
) -> pd.DataFrame:
    audio_dir = Path(audio_dir)
    parquet_path = Path(parquet_path)
    output_jsonl = Path(output_jsonl)

    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet not found: {parquet_path}")

    print(f"Loading raw dataset from {parquet_path}...")
    df = pd.read_parquet(parquet_path)

    print("Scanning audio folder for existing resampled files...")
    existing_wavs = list_numeric_wavs(audio_dir)
    print(f"Found {len(existing_wavs)} valid wav files in {audio_dir}.")
    if not existing_wavs:
        raise FileNotFoundError(f"No resampled wav files found in {audio_dir}")

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print("🔄 Loading ECAPA-TDNN speaker encoder...")
    speaker_encoder = _load_encoder(str(pretrained_dir), device)

    embeddings = []
    valid_indices: list[int] = []
    print("🎙️ Extracting speaker embeddings...")
    for idx in tqdm(existing_wavs):
        audio_path = audio_dir / f"{idx}.wav"
        try:
            data, fs = sf.read(str(audio_path))
            if len(data.shape) > 1:
                data = data.mean(axis=-1)
            signal = torch.from_numpy(data).float().unsqueeze(0)
            if fs != 16000:
                signal = torchaudio.functional.resample(signal, orig_freq=fs, new_freq=16000)
            with torch.no_grad():
                emb = speaker_encoder.encode_batch(signal.to(speaker_encoder.device))
                emb = emb.squeeze().cpu().numpy()
            embeddings.append(emb)
            valid_indices.append(idx)
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: Failed to extract embedding for {audio_path}: {exc}")

    if not embeddings:
        raise RuntimeError("Failed to extract any speaker embeddings.")

    print(f"Extracted {len(embeddings)} speaker embeddings successfully.")
    embeddings_norm = normalize(np.array(embeddings), norm="l2")
    print("🧩 Grouping similar voices together using Cosine Distance Clustering...")
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=distance_threshold,
    )
    labels = clustering.fit_predict(embeddings_norm)
    num_speakers = len(set(labels))
    print(f"🎉 Discovered {num_speakers} unique speakers in your dataset!")

    speaker_mapping = {idx: f"spk_{label:03d}" for idx, label in zip(valid_indices, labels)}
    selected_df = df.iloc[valid_indices].copy()
    selected_df["speaker_id"] = selected_df.index.map(speaker_mapping)
    selected_df["audio_path"] = [f"audio/{idx}.wav" for idx in valid_indices]

    print("🔗 Creating speaker-matched reference mappings...")
    ref_audio_map = {}
    for spk_id, group in selected_df.groupby("speaker_id"):
        ref_audio_map[spk_id] = group.iloc[0]["audio_path"]
    selected_df["ref_audio"] = selected_df["speaker_id"].map(ref_audio_map)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    print(f"💾 Saving speaker-matched training data to {output_jsonl}...")
    with output_jsonl.open("w", encoding="utf-8") as handle:
        for _, row in selected_df.iterrows():
            obj = {
                "audio": row["audio_path"],
                "text": row["sentence"],
                "ref_audio": row["ref_audio"],
                "speaker_id": row["speaker_id"],
            }
            handle.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"✅ Saved! {output_jsonl} now has {len(selected_df)} speaker-matched entries.")
    print("\nTop 10 speakers by audio count:")
    print(selected_df["speaker_id"].value_counts().head(10))
    return selected_df
