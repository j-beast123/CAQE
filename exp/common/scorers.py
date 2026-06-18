from collections import Counter

import torch
import torch.nn.functional as F
from tqdm import tqdm


def mlm_probs_batch(
    model, tokenizer, sentences: list[str], token_positions: list[int],
    device, batch_size: int = 32,
) -> list[torch.Tensor]:
    """Returns [vocab_size] softmax tensors for each (sentence, masked position) pair."""
    results: list[torch.Tensor | None] = [None] * len(sentences)
    for i in tqdm(range(0, len(sentences), batch_size), desc="  MLM fwd", leave=False):
        batch_sents = sentences[i:i + batch_size]
        batch_pos = token_positions[i:i + batch_size]

        enc = tokenizer(batch_sents, return_tensors="pt", padding=True, truncation=True)
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)

        masked = input_ids.clone()
        for j, pos in enumerate(batch_pos):
            masked[j, pos] = tokenizer.mask_token_id

        with torch.no_grad():
            logits = model(input_ids=masked, attention_mask=attn).logits

        for j, pos in enumerate(batch_pos):
            results[i + j] = F.softmax(logits[j, pos], dim=-1).cpu()

    return results


def ntp_probs_batch(
    model, tokenizer, sentences: list[str], token_positions: list[int],
    device, batch_size: int = 16,
) -> list[torch.Tensor | None]:
    """Returns [vocab_size] softmax tensors; None where token_pos == 0."""
    results: list[torch.Tensor | None] = [None] * len(sentences)
    valid = [(i, s, p) for i, (s, p) in enumerate(zip(sentences, token_positions)) if p > 0]

    for batch_start in tqdm(range(0, len(valid), batch_size), desc="  NTP fwd", leave=False):
        batch = valid[batch_start:batch_start + batch_size]
        orig_idxs = [item[0] for item in batch]
        batch_sents = [item[1] for item in batch]
        batch_pos = [item[2] for item in batch]

        enc = tokenizer(batch_sents, return_tensors="pt", padding=True, truncation=True)
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)

        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attn).logits

        for j, (orig_i, pos) in enumerate(zip(orig_idxs, batch_pos)):
            results[orig_i] = F.softmax(logits[j, pos - 1], dim=-1).cpu()

    return results


def caqe_probs_batch(
    caqe_model, backbone, tokenizer,
    sentences: list[str], token_positions: list[int],
    backbone_type: str, device, batch_size: int = 32,
) -> list[torch.Tensor | None]:
    """Returns [vocab_size] CAQE classifier softmax tensors; None where token_pos == 0 (NTP)."""
    results: list[torch.Tensor | None] = [None] * len(sentences)
    valid = [
        (i, s, p) for i, (s, p) in enumerate(zip(sentences, token_positions))
        if backbone_type == "mlm" or p > 0
    ]

    for batch_start in tqdm(range(0, len(valid), batch_size), desc="  CAQE fwd", leave=False):
        batch = valid[batch_start:batch_start + batch_size]
        orig_idxs = [item[0] for item in batch]
        batch_sents = [item[1] for item in batch]
        batch_pos = [item[2] for item in batch]

        enc = tokenizer(batch_sents, return_tensors="pt", padding=True, truncation=True)
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)

        with torch.no_grad():
            if backbone_type == "mlm":
                masked = input_ids.clone()
                for j, pos in enumerate(batch_pos):
                    masked[j, pos] = tokenizer.mask_token_id
                h = backbone(input_ids=masked, attention_mask=attn).last_hidden_state
                h_target = torch.stack([h[j, pos] for j, pos in enumerate(batch_pos)])
            else:
                h = backbone(input_ids=input_ids, attention_mask=attn).last_hidden_state
                h_target = torch.stack([h[j, pos - 1] for j, pos in enumerate(batch_pos)])

            z_q = caqe_model.encode_and_quantize(h_target)
            h_hat = caqe_model.vqvae.decoder(z_q)
            logits = caqe_model.classifier(h_hat)

        for j, orig_i in enumerate(orig_idxs):
            results[orig_i] = F.softmax(logits[j], dim=-1).cpu()

    return results


def build_freq_probs(tokenizer, entries: list[dict], vocab_size: int) -> torch.Tensor:
    """Builds a unigram frequency distribution over all CoInCo sentences."""
    counts = Counter()
    special_ids = set(tokenizer.all_special_ids)
    for entry in entries:
        ids = tokenizer(entry["sentence"], add_special_tokens=False)["input_ids"]
        counts.update(tid for tid in ids if tid not in special_ids)

    freq = torch.zeros(vocab_size)
    for tid, cnt in counts.items():
        freq[tid] = cnt
    total = freq.sum()
    return freq / total if total > 0 else freq
