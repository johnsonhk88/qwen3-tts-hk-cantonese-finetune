"""Checkpoint export: talker config, codec embedding injection, safetensors write."""

from __future__ import annotations

import json
import os
import shutil
from typing import Mapping

import torch
from safetensors.torch import save_file

from qwen3_tts_ft.train.lora import clean_merged_state_dict


def write_custom_voice_config(init_model_path: str, output_dir: str, spk_id: dict[str, int]) -> None:
    input_config = os.path.join(init_model_path, "config.json")
    output_config = os.path.join(output_dir, "config.json")
    with open(input_config, "r", encoding="utf-8") as handle:
        config_dict = json.load(handle)
    config_dict["tts_model_type"] = "custom_voice"
    talker_config = config_dict.get("talker_config", {})
    talker_config["spk_id"] = spk_id
    talker_config["spk_is_dialect"] = {name: False for name in spk_id}
    config_dict["talker_config"] = talker_config
    with open(output_config, "w", encoding="utf-8") as handle:
        json.dump(config_dict, handle, indent=2, ensure_ascii=False)


def drop_speaker_encoder(state_dict: dict) -> dict:
    for key in [k for k in state_dict if k.startswith("speaker_encoder")]:
        del state_dict[key]
    return state_dict


def inject_speaker_embeddings(state_dict, embeddings_by_slot: Mapping[int, torch.Tensor]) -> None:
    codec_key = next(k for k in state_dict if k.endswith("codec_embedding.weight"))
    weight = state_dict[codec_key]
    if max(embeddings_by_slot) >= weight.shape[0]:
        raise ValueError("speaker slot exceeds codec embedding table size")
    for slot_id, embedding in embeddings_by_slot.items():
        state_dict[codec_key][slot_id] = embedding.to(weight.device).to(weight.dtype)


@torch.inference_mode()
def build_speaker_embedding(dataset, speaker_model, ref_audio_path: str) -> torch.Tensor:
    wav, sr = dataset._load_audio_to_np(ref_audio_path)
    ref_mel = dataset.extract_mels(audio=wav, sr=sr)
    return speaker_model.speaker_encoder(ref_mel.to(speaker_model.device).to(speaker_model.dtype)).detach()[0]


def copy_base_and_write(
    init_model_path: str,
    output_dir: str,
    state_dict,
    spk_id: dict[str, int],
    embeddings_by_slot: Mapping[int, torch.Tensor],
) -> str:
    os.makedirs(os.path.dirname(output_dir) or ".", exist_ok=True)
    shutil.copytree(init_model_path, output_dir, dirs_exist_ok=True)
    write_custom_voice_config(init_model_path, output_dir, spk_id)
    drop_speaker_encoder(state_dict)
    inject_speaker_embeddings(state_dict, embeddings_by_slot)
    save_path = os.path.join(output_dir, "model.safetensors")
    save_file(state_dict, save_path)
    return save_path


def export_lora_epoch_checkpoint(
    init_model_path: str,
    output_dir: str,
    peft_model,
    spk_id: dict[str, int],
    embeddings_by_slot: Mapping[int, torch.Tensor],
) -> str:
    peft_model.merge_adapter()
    state_dict = clean_merged_state_dict(peft_model)
    save_path = copy_base_and_write(init_model_path, output_dir, state_dict, spk_id, embeddings_by_slot)
    peft_model.unmerge_adapter()
    return save_path


def export_lora_final(
    init_model_path: str,
    output_dir: str,
    peft_model,
    spk_id: dict[str, int],
    embeddings_by_slot: Mapping[int, torch.Tensor],
) -> str:
    shutil.copytree(init_model_path, output_dir, dirs_exist_ok=True)
    clean_model = peft_model.merge_and_unload()
    state_dict = {k: v.detach().to("cpu") for k, v in clean_model.state_dict().items()}
    write_custom_voice_config(init_model_path, output_dir, spk_id)
    drop_speaker_encoder(state_dict)
    inject_speaker_embeddings(state_dict, embeddings_by_slot)
    save_path = os.path.join(output_dir, "model.safetensors")
    save_file(state_dict, save_path)
    peft_model.save_pretrained(os.path.join(output_dir, "lora_adapter"))
    return save_path


def export_full_checkpoint(
    init_model_path: str,
    output_dir: str,
    model,
    spk_id: dict[str, int],
    embeddings_by_slot: Mapping[int, torch.Tensor],
) -> str:
    state_dict = {k: v.detach().to("cpu") for k, v in model.state_dict().items()}
    return copy_base_and_write(init_model_path, output_dir, state_dict, spk_id, embeddings_by_slot)
