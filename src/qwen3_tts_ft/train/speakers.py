"""Speaker slot mapping for multi-speaker LoRA export."""

from __future__ import annotations


def build_speaker_slot_map(train_data: list[dict[str, object]], start_slot: int = 3000) -> dict[str, int]:
    speakers = sorted({str(sample["speaker_id"]) for sample in train_data})
    return {speaker_id: start_slot + i for i, speaker_id in enumerate(speakers)}


def build_first_ref_audio_map(train_data: list[dict[str, object]]) -> dict[str, str]:
    first_ref_audio: dict[str, str] = {}
    for sample in train_data:
        speaker_id = str(sample["speaker_id"])
        ref_audio = str(sample["ref_audio"])
        if speaker_id in first_ref_audio and first_ref_audio[speaker_id] != ref_audio:
            raise ValueError(f"speaker_id {speaker_id} has conflicting ref_audio values")
        first_ref_audio.setdefault(speaker_id, ref_audio)
    return first_ref_audio


def require_speaker_ids(train_data: list[dict[str, object]]) -> None:
    missing = [i for i, sample in enumerate(train_data) if "speaker_id" not in sample]
    if missing:
        raise ValueError(
            "multi-speaker training requires speaker_id on every JSONL line "
            f"(first missing at index {missing[0]})"
        )
