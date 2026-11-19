"""Cantonese + English code-mixing WER/CER."""

from __future__ import annotations

import re


def clean_reference_text(text_field: str) -> str:
    """Remove training prefix if present (for compatibility with ASR-style data)."""
    if "<asr_text>" in text_field:
        return text_field.split("<asr_text>", 1)[1].strip()
    return text_field.strip()


def tokenize_mixed_text(text: str) -> list[str]:
    """Custom tokenizer for Cantonese + English code-mixing."""
    text = re.sub(r"([a-zA-Z0-9\'\-]+)", r" \1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()


def compute_wer_cer(ref_text: str, pred_text: str) -> dict:
    import jiwer
    ref_tokens = tokenize_mixed_text(ref_text)
    pred_tokens = tokenize_mixed_text(pred_text)
    ref_str = " ".join(ref_tokens)
    pred_str = " ".join(pred_tokens)

    wer_output = jiwer.process_words(ref_str, pred_str)
    wer_sub = wer_output.substitutions
    wer_del = wer_output.deletions
    wer_ins = wer_output.insertions
    wer_errors = wer_sub + wer_del + wer_ins
    ref_words = len(ref_tokens) or 1
    wer = wer_errors / ref_words if ref_words > 0 else 0.0

    cer_output = jiwer.process_characters(ref_text, pred_text)
    cer_sub = cer_output.substitutions
    cer_del = cer_output.deletions
    cer_ins = cer_output.insertions
    cer_errors = cer_sub + cer_del + cer_ins
    ref_chars = len(cer_output.references[0]) if cer_output.references else 1
    cer = cer_errors / ref_chars if ref_chars > 0 else 0.0

    return {
        "cer": cer,
        "wer": wer,
        "ref_tokens": ref_tokens,
        "pred_tokens": pred_tokens,
        "ref_words": ref_words,
        "wer_sub": wer_sub,
        "wer_del": wer_del,
        "wer_ins": wer_ins,
        "wer_errors": wer_errors,
        "ref_chars": ref_chars,
        "cer_sub": cer_sub,
        "cer_del": cer_del,
        "cer_ins": cer_ins,
        "cer_errors": cer_errors,
        "ref_chars_array": ", ".join(cer_output.references[0]) if cer_output.references else "",
        "pred_chars_array": ", ".join(cer_output.hypotheses[0]) if cer_output.hypotheses else "",
    }
