import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import yaml
from transformers import (AutoConfig, AutoModel, AutoModelForCausalLM,
                          AutoModelForMaskedLM, AutoTokenizer)

from exp.common.data import load_coinco
from exp.common.metrics import compute_delta_p
from exp.common.plots import plot_delta_p_violin
from exp.common.scorers import (build_freq_probs, caqe_probs_batch,
                                mlm_probs_batch, ntp_probs_batch)
from exp.common.token_alignment import find_token_pos
from models.caqe import CAQE


def _input_device(model) -> torch.device:
    """Returns the device of the first model parameter (safe with device_map='auto')."""
    return next(model.parameters()).device


def _load_lm(backbone_type, model_hf_id):
    if backbone_type == "mlm":
        return AutoModelForMaskedLM.from_pretrained(
            model_hf_id, dtype=torch.bfloat16, device_map="auto"
        ).eval()
    return AutoModelForCausalLM.from_pretrained(
        model_hf_id, dtype=torch.bfloat16, device_map="auto"
    ).eval()


def _load_caqe(ckpt_path, model_hf_id, backbone_cfg, models_cfg, device):
    backbone_model = AutoModel.from_pretrained(
        model_hf_id, dtype=torch.bfloat16, device_map="auto"
    ).eval()
    caqe_model = CAQE(backbone_cfg.hidden_size, backbone_cfg.vocab_size, models_cfg["caqe"])
    caqe_model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"])
    return backbone_model, caqe_model.eval().to(device)


def _filter_valid(entries, tokenizer, backbone_type) -> list[tuple[dict, int]]:
    valid = []
    for entry in entries:
        pos = find_token_pos(tokenizer, entry["sentence"], entry["target"])
        if pos is None:
            continue
        if backbone_type == "ntp" and pos == 0:
            continue
        valid.append((entry, pos))
    return valid


def _batch_lm_probs(lm_model, tokenizer, sentences, positions, backbone_type, device):
    if backbone_type == "mlm":
        return mlm_probs_batch(lm_model, tokenizer, sentences, positions, device)
    return ntp_probs_batch(lm_model, tokenizer, sentences, positions, device)


def _collect(probs_iter, valid, tokenizer, key, delta_p):
    for (entry, _), probs in zip(valid, probs_iter):
        if probs is None:
            continue
        dp = compute_delta_p(probs, tokenizer, entry["target"], entry["substitutes"])
        if dp is not None:
            delta_p[key].append(dp)


def _accumulate(valid, lm_prob_list, caqe_prob_list, freq_probs, tokenizer, method_name):
    delta_p: dict[str, list[float]] = {method_name: [], "Freq": []}
    if caqe_prob_list is not None:
        delta_p[f"CAQE-{method_name}"] = []

    _collect(lm_prob_list, valid, tokenizer, method_name, delta_p)
    _collect(itertools.repeat(freq_probs), valid, tokenizer, "Freq", delta_p)
    if caqe_prob_list is not None:
        _collect(caqe_prob_list, valid, tokenizer, f"CAQE-{method_name}", delta_p)

    return delta_p


def run_one(backbone_type, model_key, model_hf_id, coinco_path, ckpt_path,
            models_cfg, out_json, device):
    """Runs delta-P for a single backbone/model and returns the delta_p dict."""
    print(f"\n── {model_key} ({backbone_type.upper()}) ──────────────────────")
    print(f"Loading: {model_hf_id}")

    tokenizer = AutoTokenizer.from_pretrained(model_hf_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    backbone_cfg = AutoConfig.from_pretrained(model_hf_id)
    lm_model = _load_lm(backbone_type, model_hf_id)

    caqe_model, backbone_model = None, None
    if ckpt_path is not None:
        print(f"Loading CAQE from: {ckpt_path}")
        backbone_model, caqe_model = _load_caqe(ckpt_path, model_hf_id, backbone_cfg, models_cfg, device)

    entries = load_coinco(coinco_path)
    freq_probs = build_freq_probs(tokenizer, entries, backbone_cfg.vocab_size)

    valid = _filter_valid(entries, tokenizer, backbone_type)
    print(f"  valid: {len(valid)}/{len(entries)}")
    sentences = [e["sentence"] for e, _ in valid]
    positions = [pos for _, pos in valid]

    lm_device = _input_device(lm_model)
    lm_prob_list = _batch_lm_probs(lm_model, tokenizer, sentences, positions, backbone_type, lm_device)

    caqe_prob_list = None
    if caqe_model is not None:
        bb_device = _input_device(backbone_model)
        caqe_prob_list = caqe_probs_batch(
            caqe_model, backbone_model, tokenizer, sentences, positions, backbone_type, bb_device
        )

    method_name = f"{backbone_type.upper()}-{model_key}"
    delta_p = _accumulate(valid, lm_prob_list, caqe_prob_list, freq_probs, tokenizer, method_name)

    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(delta_p, f)
        print(f"Saved: {out_json}")

    for method, values in delta_p.items():
        if values:
            print(f"  {method}: n={len(values)}, mean={sum(values)/len(values):.6f}")

    del lm_model, backbone_model, caqe_model
    torch.cuda.empty_cache()

    return delta_p


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=["mlm", "ntp"])
    parser.add_argument("--model", help="model key from configs/models.yaml")
    parser.add_argument("--ckpt", default=None, help="CAQE checkpoint (.pt)")
    parser.add_argument("--coinco", default="data/exp_dataset/coinco.txt")
    parser.add_argument("--out", default="exp/results/delta_p/delta_p.png")
    parser.add_argument("--out_dir", default="exp/results/delta_p", help="directory for per-model JSON files (used with --all)")
    parser.add_argument("--all", action="store_true", help="run all backbones in models.yaml sequentially")
    parser.add_argument("--combine", nargs="+", metavar="JSON", help="merge existing JSON files into one violin")
    return parser.parse_args()


def _combine_jsons(json_paths: list[str], out_png: str):
    merged: dict[str, list[float]] = {}
    for path in json_paths:
        with open(path) as f:
            for method, values in json.load(f).items():
                merged.setdefault(method, []).extend(values)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plot_delta_p_violin(merged, out_png)
    for method, values in merged.items():
        if values:
            print(f"{method}: n={len(values)}, mean={sum(values)/len(values):.6f}")


def _run_all(models_cfg, args, device):
    merged: dict[str, list[float]] = {}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for backbone_type, models in models_cfg["backbone"].items():
        for model_key, model_hf_id in models.items():
            out_json = str(out_dir / f"delta_p_{model_key}.json")
            result = run_one(backbone_type, model_key, model_hf_id,
                             args.coinco, args.ckpt, models_cfg, out_json, device)
            for method, values in result.items():
                merged.setdefault(method, []).extend(values)
    plot_delta_p_violin(merged, args.out)
    print(f"\nSaved combined plot: {args.out}")


def main():
    args = parse_args()

    if args.combine:
        _combine_jsons(args.combine, args.out)
        return

    with open("configs/models.yaml") as f:
        models_cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.all:
        _run_all(models_cfg, args, device)
        return

    if not args.backbone or not args.model:
        print("error: --backbone and --model are required (or use --all or --combine)")
        raise SystemExit(1)

    model_hf_id = models_cfg["backbone"][args.backbone][args.model]
    out_json = str(Path(args.out_dir) / f"delta_p_{args.model}.json")
    run_one(args.backbone, args.model, model_hf_id,
            args.coinco, args.ckpt, models_cfg, out_json, device)


if __name__ == "__main__":
    main()
