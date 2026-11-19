"""LoRA wrap and merged-state cleanup."""

from __future__ import annotations

from peft import LoraConfig, get_peft_model


def build_lora_model(
    model,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
):
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora_config)


def clean_merged_state_dict(peft_model):
    """After merge_adapter(), extract COMPLETELY clean state_dict
    - removes ALL lora_* keys
    - removes base_layer.weight → .weight
    - removes base_model.model. prefix (fixes checkpoint warnings)
    """
    raw_state = peft_model.state_dict()
    clean_dict = {}
    for k, v in raw_state.items():
        if "lora_" in k:
            continue

        clean_k = k
        if clean_k.startswith("base_model.model."):
            clean_k = clean_k[len("base_model.model."):]
        if clean_k.startswith("model."):
            clean_k = clean_k[6:]

        clean_k = clean_k.replace(".base_layer.weight", ".weight")
        clean_dict[clean_k] = v.detach().to("cpu")
    return clean_dict
