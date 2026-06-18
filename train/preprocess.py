"""
Entry point for the CAQE preprocessing pipeline.

Downloads datasets from HuggingFace, preprocesses text, and extracts LLM hidden vectors.
Specify a dataset and backbone to prepare the training data for that combination.

Output:
    data/train/preprocessed/{dataset}.jsonl
    data/train/hidden_vecs/{dataset}/{model_key}/chunk_XXXX.pt

Usage (from project root):
    python -m train.preprocess --dataset gutenberg --backbone mlm
    python -m train.preprocess --dataset opensubtitles --backbone ntp
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml

from data.extract_hidden import MLMHiddenExtractor, NTPHiddenExtractor
from data.load_corpus import GutenbergLoader, OpenSubtitlesLoader


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def resolve_models(backbone: str, models_cfg: dict) -> list[tuple[str, str, str]]:
    return [(key, hf_id, backbone) for key, hf_id in models_cfg["backbone"][backbone].items()]


def print_sentence_debug(texts: list[str], n: int, title: str) -> None:
    print(f"\n[debug] {title}: showing {min(n, len(texts)):,}/{len(texts):,} sentences")
    for idx, text in enumerate(texts[:n]):
        print(f"  #{idx:04d} chars={len(text):>4} | {text}")


def print_saved_chunk_debug(chunk_dir: Path, texts: list[str], n: int) -> None:
    chunks = sorted(chunk_dir.glob("chunk_*.pt"))
    if not chunks:
        print(f"[debug] No saved chunk files found: {chunk_dir}")
        return

    print(f"\n[debug] Saved hidden chunk check: {chunk_dir}")
    print(f"  chunk files: {len(chunks):,}")

    for chunk_path in chunks[:n]:
        data = torch.load(chunk_path, map_location="cpu", weights_only=True)
        hidden = data["hidden"]
        sentence_ids = data.get("sentence_ids")
        target_ids = data.get("target_token_ids")
        token_positions = data.get("token_positions")
        hidden_positions = data.get("hidden_positions")

        finite = torch.isfinite(hidden)
        print(f"  - {chunk_path.name}")
        print(
            "    hidden "
            f"shape={tuple(hidden.shape)} dtype={hidden.dtype} "
            f"finite={finite.all().item()} "
            f"mean={hidden.mean().item():.6f} std={hidden.std().item():.6f} "
            f"min={hidden.min().item():.6f} max={hidden.max().item():.6f}"
        )
        if sentence_ids is not None and sentence_ids.numel() > 0:
            unique_sentences = torch.unique(sentence_ids)
            first_sid = int(sentence_ids[0].item())
            last_sid = int(sentence_ids[-1].item())
            print(
                "    rows "
                f"targets={target_ids.numel() if target_ids is not None else 'n/a'} "
                f"unique_sentence_ids={unique_sentences.numel()} "
                f"sentence_id_range={first_sid}..{last_sid}"
            )

            row_count = min(n, sentence_ids.numel())
            for row_idx in range(row_count):
                sid = int(sentence_ids[row_idx].item())
                tok_pos = int(token_positions[row_idx].item()) if token_positions is not None else None
                hid_pos = int(hidden_positions[row_idx].item()) if hidden_positions is not None else None
                target = int(target_ids[row_idx].item()) if target_ids is not None else None
                sentence = texts[sid] if sid < len(texts) else "<sentence id out of range>"
                pos_text = f"token_pos={tok_pos}"
                if hid_pos is not None:
                    pos_text += f" hidden_pos={hid_pos}"
                print(f"      row#{row_idx}: sent_id={sid} target_id={target} {pos_text} | {sentence}")


def main():
    parser = argparse.ArgumentParser(
        description="CAQE preprocessing: corpus loading -> hidden vector extraction"
    )
    parser.add_argument("--dataset", choices=["gutenberg", "opensubtitles"], required=True)
    parser.add_argument("--backbone", choices=["mlm", "ntp"], required=True)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print sentence chunking, tokenization, and hidden-vector sanity checks.",
    )
    parser.add_argument(
        "--debug-samples",
        type=int,
        default=5,
        help="Number of debug examples/chunks to print when --debug is enabled.",
    )
    args = parser.parse_args()

    data_cfg = load_config("configs/data.yaml")
    pre_cfg = load_config("configs/preprocess.yaml")
    models_cfg = load_config("configs/models.yaml")

    # ─── Step 1. Load Corpus
    # loads from local JSONL if available, otherwise downloads from HuggingFace and saves
    if args.dataset == "gutenberg":
        loader = GutenbergLoader(data_cfg["gutenberg"], pre_cfg)
    else:
        loader = OpenSubtitlesLoader(data_cfg["opensubtitles"], pre_cfg)
    texts = loader.load()

    if args.debug:
        print_sentence_debug(texts, args.debug_samples, "sentence-level preprocessing before shuffle")

    # shuffle sentences so chunks contain random sentences,
    # making the tail-based train/val split representative (fixed seed keeps it consistent across backbones)
    random.seed(pre_cfg["shuffle_seed"])
    random.shuffle(texts)

    if args.debug:
        print_sentence_debug(texts, args.debug_samples, "sentences after shuffle / extraction order")

    # ─── Step 2. Extract Hidden Vectors
    # runs each model in the backbone sequentially and saves hidden vectors as chunks
    models = resolve_models(args.backbone, models_cfg)
    out_base = Path(pre_cfg["output_dir"]) / pre_cfg["hidden_vec_dir"] / args.dataset

    for model_key, hf_id, backbone_type in models:
        print(f"\n{'='*60}")
        print(f"  [{backbone_type.upper()}] {model_key}  ×  {args.dataset}")
        print(f"  Total sentences: {len(texts):,}")
        print(f"{'='*60}")

        if backbone_type == "mlm":
            extractor = MLMHiddenExtractor(model_key, hf_id, pre_cfg, debug=args.debug, debug_samples=args.debug_samples)
        else:
            extractor = NTPHiddenExtractor(model_key, hf_id, pre_cfg, debug=args.debug, debug_samples=args.debug_samples)

        extractor.extract(texts, out_base)
        if args.debug:
            print_saved_chunk_debug(out_base / model_key, texts, args.debug_samples)


if __name__ == "__main__":
    main()
