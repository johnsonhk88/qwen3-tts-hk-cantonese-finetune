"""Shared Qwen3-TTS training loop (LoRA or full FT, single or multi-speaker)."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from accelerate import Accelerator
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoConfig, get_linear_schedule_with_warmup

from qwen3_tts_ft.config import cfg_get, project_root, resolve_path
from qwen3_tts_ft.data.dataset import TTSDataset
from qwen3_tts_ft.data.io import load_jsonl
from qwen3_tts_ft.tracking.mlflow_utils import flatten_params, log_metrics, setup_mlflow, start_run
from qwen3_tts_ft.train.export import (
    build_speaker_embedding,
    export_full_checkpoint,
    export_lora_epoch_checkpoint,
    export_lora_final,
)
from qwen3_tts_ft.train.lora import build_lora_model
from qwen3_tts_ft.train.speakers import (
    build_first_ref_audio_map,
    build_speaker_slot_map,
    require_speaker_ids,
)


def _compute_loss(model, batch):
    input_ids = batch["input_ids"]
    codec_ids = batch["codec_ids"]
    ref_mels = batch["ref_mels"]
    text_embedding_mask = batch["text_embedding_mask"]
    codec_embedding_mask = batch["codec_embedding_mask"]
    attention_mask = batch["attention_mask"]
    codec_0_labels = batch["codec_0_labels"]
    codec_mask = batch["codec_mask"]

    speaker_embedding = model.speaker_encoder(
        ref_mels.to(model.device).to(model.dtype)
    ).detach()

    input_text_ids = input_ids[:, :, 0]
    input_codec_ids = input_ids[:, :, 1]

    text_emb = model.talker.model.text_embedding(input_text_ids)
    input_text_embedding = model.talker.text_projection(text_emb) * text_embedding_mask
    input_codec_embedding = model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
    input_codec_embedding[:, 6, :] = speaker_embedding

    input_embeddings = input_text_embedding + input_codec_embedding

    for i in range(1, 16):
        codec_i_embedding = model.talker.code_predictor.get_input_embeddings()[i - 1](
            codec_ids[:, :, i]
        )
        codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
        input_embeddings = input_embeddings + codec_i_embedding

    outputs = model.talker(
        inputs_embeds=input_embeddings[:, :-1, :],
        attention_mask=attention_mask[:, :-1],
        labels=codec_0_labels[:, 1:],
        output_hidden_states=True,
    )

    hidden_states = outputs.hidden_states[0][-1]
    talker_hidden_states = hidden_states[codec_mask[:, :-1]]
    talker_codec_ids = codec_ids[codec_mask]

    _, sub_talker_loss = model.talker.forward_sub_talker_finetune(
        talker_codec_ids, talker_hidden_states
    )
    loss = outputs.loss + 0.3 * sub_talker_loss
    return loss, speaker_embedding


def run_training(cfg: dict) -> None:
    root = Path(cfg.get("_project_root") or project_root())
    method = cfg_get(cfg, "train", "method", default="lora")
    speaker_mode = cfg_get(cfg, "data", "speaker_mode", default="single")
    speaker_name = cfg_get(cfg, "data", "speaker_name", default="hk_cantonese_speaker")
    init_model_path = str(resolve_path(cfg_get(cfg, "model", "init_model_path"), root))
    output_dir = str(resolve_path(cfg_get(cfg, "model", "output_dir"), root))
    train_jsonl = resolve_path(cfg_get(cfg, "data", "train_jsonl"), root)
    data_root = resolve_path(cfg_get(cfg, "data", "root", default="Dataset-Cantonese-Training"), root)

    batch_size = int(cfg_get(cfg, "train", "batch_size", default=1))
    lr = float(cfg_get(cfg, "train", "lr", default=2e-4 if method == "lora" else 2e-6))
    num_epochs = int(cfg_get(cfg, "train", "num_epochs", default=10))
    grad_accum = int(cfg_get(cfg, "train", "gradient_accumulation_steps", default=8 if method == "lora" else 4))
    attn_implementation = cfg_get(cfg, "train", "attn_implementation", default="sdpa")
    warmup_ratio = float(cfg_get(cfg, "train", "warmup_ratio", default=0.1))
    lora_rank = int(cfg_get(cfg, "train", "lora_rank", default=8))
    lora_alpha = int(cfg_get(cfg, "train", "lora_alpha", default=16))
    lora_dropout = float(cfg_get(cfg, "train", "lora_dropout", default=0.05))
    weight_decay = float(cfg_get(cfg, "train", "weight_decay", default=0.01))
    max_grad_norm = float(cfg_get(cfg, "train", "max_grad_norm", default=1.0))
    log_every = int(cfg_get(cfg, "train", "log_every", default=10))
    slot_start = int(cfg_get(cfg, "train", "speaker_slot_start", default=3000))

    if train_jsonl is None or not Path(train_jsonl).exists():
        raise SystemExit(f"train_jsonl not found: {train_jsonl}")

    default_experiment = "Qwen3-TTS-LoRA-Finetune" if method == "lora" else "Qwen3-TTS-Finetune"
    setup_mlflow(cfg, default_experiment)

    accelerator = Accelerator(gradient_accumulation_steps=grad_accum, mixed_precision="bf16")

    if method == "lora" and speaker_mode == "multi":
        run_name = f"lora-multi-speaker-r{lora_rank}-bs{batch_size}-warmup{warmup_ratio}"
    elif method == "lora":
        run_name = f"lora-r{lora_rank}-{speaker_name}-bs{batch_size}-warmup{warmup_ratio}"
    else:
        run_name = f"finetune-{speaker_name}-bs{batch_size}-lr{lr}"

    os.makedirs(output_dir, exist_ok=True)

    with start_run(run_name, flatten_params(cfg) if accelerator.is_main_process else None, log=accelerator.is_main_process):
        load_kwargs = {"attn_implementation": attn_implementation}
        if method == "lora":
            load_kwargs["dtype"] = torch.bfloat16
        else:
            load_kwargs["torch_dtype"] = torch.bfloat16

        qwen3tts = Qwen3TTSModel.from_pretrained(init_model_path, **load_kwargs)
        model_config = AutoConfig.from_pretrained(init_model_path)

        trainable = qwen3tts.model
        if method == "lora":
            trainable = build_lora_model(qwen3tts.model, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
            if accelerator.is_main_process:
                trainable.print_trainable_parameters()

        train_data = load_jsonl(train_jsonl, data_root=data_root)
        speaker_slot_map = None
        first_ref_audio_map = None
        if speaker_mode == "multi":
            require_speaker_ids(train_data)
            speaker_slot_map = build_speaker_slot_map(train_data, start_slot=slot_start)
            first_ref_audio_map = build_first_ref_audio_map(train_data)

        dataset = TTSDataset(train_data, qwen3tts.processor, model_config)
        export_dataset = TTSDataset([], qwen3tts.processor, model_config)
        train_dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=dataset.collate_fn,
        )

        optimizer = AdamW(trainable.parameters(), lr=lr, weight_decay=weight_decay)
        model, optimizer, train_dataloader = accelerator.prepare(trainable, optimizer, train_dataloader)

        scheduler = None
        if method == "lora":
            total_steps = len(train_dataloader) * num_epochs
            warmup_steps = int(warmup_ratio * total_steps)
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
            scheduler = accelerator.prepare(scheduler)

        target_speaker_embedding = None
        model.train()
        global_step = 0

        def embeddings_for_export(unwrapped):
            if speaker_mode == "multi":
                return {
                    slot: build_speaker_embedding(export_dataset, unwrapped, first_ref_audio_map[spk])
                    for spk, slot in speaker_slot_map.items()
                }, speaker_slot_map
            return {slot_start: target_speaker_embedding[0].detach()}, {speaker_name: slot_start}

        for epoch in range(num_epochs):
            if accelerator.is_main_process:
                print(f"\n=== Starting Epoch {epoch} ===")

            epoch_loss = 0.0
            num_batches = 0

            for step, batch in enumerate(train_dataloader):
                with accelerator.accumulate(model):
                    loss, speaker_embedding = _compute_loss(model, batch)
                    if target_speaker_embedding is None:
                        target_speaker_embedding = speaker_embedding

                    accelerator.backward(loss)

                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
                        if method == "lora":
                            optimizer.step()
                            if scheduler is not None:
                                scheduler.step()
                            optimizer.zero_grad()

                    if method != "lora":
                        optimizer.step()
                        optimizer.zero_grad()

                current_loss = loss.item()
                epoch_loss += current_loss
                num_batches += 1
                global_step += 1

                if step % log_every == 0:
                    if scheduler is not None:
                        current_lr = scheduler.get_last_lr()[0]
                        accelerator.print(
                            f"Epoch {epoch} | Step {step} | Loss: {current_loss:.4f} | LR: {current_lr:.2e}"
                        )
                        if accelerator.is_main_process:
                            log_metrics({"train_loss": current_loss, "learning_rate": current_lr}, step=global_step)
                    else:
                        accelerator.print(f"Epoch {epoch} | Step {step} | Loss: {current_loss:.4f}")
                        if accelerator.is_main_process:
                            log_metrics({"train_loss": current_loss}, step=global_step)

            if num_batches > 0:
                epoch_avg_loss = epoch_loss / num_batches
                if accelerator.is_main_process:
                    print(f"✅ Epoch {epoch} finished | Avg Loss: {epoch_avg_loss:.4f}")
                    log_metrics({"epoch_avg_loss": epoch_avg_loss}, step=epoch)

            if accelerator.is_main_process and num_batches > 0:
                ckpt_dir = os.path.join(output_dir, f"checkpoint-epoch-{epoch}")
                print(f"Saving checkpoint to: {ckpt_dir}")
                unwrapped = accelerator.unwrap_model(model)
                embeddings_by_slot, spk_id = embeddings_for_export(unwrapped)
                if method == "lora":
                    save_path = export_lora_epoch_checkpoint(
                        init_model_path, ckpt_dir, unwrapped, spk_id, embeddings_by_slot
                    )
                else:
                    save_path = export_full_checkpoint(
                        init_model_path, ckpt_dir, unwrapped, spk_id, embeddings_by_slot
                    )
                print(f"✅ Checkpoint saved at {save_path}")

        if method == "lora" and accelerator.is_main_process:
            print("\n=== Creating final_merged folder ===")
            final_dir = os.path.join(output_dir, "final_merged")
            unwrapped = accelerator.unwrap_model(model)
            embeddings_by_slot, spk_id = embeddings_for_export(unwrapped)
            save_path = export_lora_final(init_model_path, final_dir, unwrapped, spk_id, embeddings_by_slot)
            print(f"✅ Final merged model saved at {final_dir} ({save_path})")

        if accelerator.is_main_process:
            print("Training finished successfully. Checkpoints saved locally.")
