from collections import Counter

import numpy as np
import torch


def word_prob(probs: torch.Tensor, tokenizer, word: str) -> float | None:
    """Returns P(first subword token of word) from the distribution.

    Prepends a space so BPE tokenizers (RoBERTa, ModernBERT) produce the
    in-context token (e.g., Ġhappy) rather than the standalone form.
    BERT-style tokenizers ignore the leading space, so this is safe for all.
    """
    ids = tokenizer.encode(" " + word, add_special_tokens=False)
    if not ids:
        return None
    return probs[ids[0]].item()


def compute_delta_p(
    probs: torch.Tensor,
    tokenizer,
    target: str,
    substitutes: dict[str, int],
) -> float | None:
    """Returns P(original | context) - P(best substitute | context)."""
    p_target = word_prob(probs, tokenizer, target)
    if p_target is None:
        return None

    best_sub = max(substitutes, key=substitutes.get)
    p_sub = word_prob(probs, tokenizer, best_sub)
    if p_sub is None:
        return None

    return p_target - p_sub


def compute_sentence_entropy_means(estimator, sentence_meta: list[dict]) -> dict[int, float]:
    """Returns sentence_id -> mean per-token entropy."""
    result = {}
    for meta in sentence_meta:
        h = estimator.run_from_texts([meta["sentence"]])
        result[meta["sentence_id"]] = h.mean().item() if len(h) > 0 else float("nan")
    return result
