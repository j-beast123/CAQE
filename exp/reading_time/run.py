"""
RT experiment on Natural Stories with forward selection and final model tables.

Usage:
    python -m exp.reading_time.run --stories data/all_stories.tok --rts data/processed_RTs.tsv \
        --ckpt_dir ckpts --out_dir exp/results/reading_time
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import pandas as pd
import torch
import yaml
from transformers import AutoConfig

from data.extract_hidden import MLMHiddenExtractor, NTPHiddenExtractor
from exp.common.data import (
    add_rt_response_columns,
    build_dataframe,
    build_sentence_meta,
    filter_rt_outliers,
    load_rts,
    load_stories,
)
from exp.common.entropy import CAQEEntropy, MLMEntropy, NTPEntropy
from exp.common.metrics import compute_sentence_entropy_means
from exp.common.statistics import (
    bic_posterior_probs_from_bics,
    bic_posterior_probs_from_results,
    fit_lmm,
    forward_select_lrt,
    prepare_lmm_dataframe,
    summarize_model_fit,
)
from models.caqe import CAQE


SELECTION_MODELS = {
    "mlm": "bert",
    "ntp": "llama3_3b",
}

INTERACTION_TERMS = ["x_punct", "x_func", "x_sos", "x_eos"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stories", required=True, help="path to all_stories.tok")
    parser.add_argument("--rts", required=True, help="path to processed_RTs.tsv")
    parser.add_argument("--ckpt_dir", default=None, help="directory containing caqe_{model}.pt checkpoints")
    parser.add_argument("--out_dir", default="exp/results/reading_time")
    parser.add_argument("--selection_alpha", type=float, default=0.05)
    return parser.parse_args()


def _load_configs():
    with open("configs/models.yaml") as f:
        models_cfg = yaml.safe_load(f)
    with open("configs/preprocess.yaml") as f:
        preprocess_cfg = yaml.safe_load(f)
    return models_cfg, preprocess_cfg


def _compute_metric_map(
    backbone_type,
    model_key,
    model_hf_id,
    preprocess_cfg,
    sentence_meta,
    ckpt_dir,
    caqe_cfg,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    method_name = "MLM" if backbone_type == "mlm" else "NTP"
    metric_maps = {}

    lm_estimator = (
        MLMEntropy(model_hf_id, preprocess_cfg)
        if backbone_type == "mlm"
        else NTPEntropy(model_hf_id, preprocess_cfg)
    )
    print(f"Computing {method_name} entropy for {model_key}...")
    metric_maps[method_name] = compute_sentence_entropy_means(lm_estimator, sentence_meta)
    lm_estimator.unload()
    del lm_estimator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if ckpt_dir is not None:
        ckpt_path = Path(ckpt_dir) / f"caqe_{model_key}.pt"
        if ckpt_path.exists():
            print(f"Computing CAQE entropy for {model_key} from {ckpt_path}...")
            backbone_cfg = AutoConfig.from_pretrained(model_hf_id)
            caqe_model = CAQE(backbone_cfg.hidden_size, backbone_cfg.vocab_size, caqe_cfg)
            caqe_model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"])
            caqe_model.eval().to(device)

            extractor = (
                MLMHiddenExtractor(model_key, model_hf_id, preprocess_cfg)
                if backbone_type == "mlm"
                else NTPHiddenExtractor(model_key, model_hf_id, preprocess_cfg)
            )
            caqe_estimator = CAQEEntropy(caqe_model, device, extractor=extractor)
            metric_maps["CAQE"] = compute_sentence_entropy_means(caqe_estimator, sentence_meta)
            caqe_estimator.unload()
            del caqe_estimator, caqe_model, extractor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            print(f"Skipping CAQE for {model_key}: checkpoint not found at {ckpt_path}")

    return metric_maps


def _candidate_terms(metric: str) -> list[str]:
    return INTERACTION_TERMS + [f"{metric}:{term}" for term in INTERACTION_TERMS]


def _prepare_base_dataframe(sentence_meta, rts_raw):
    df = build_dataframe(sentence_meta, rts_raw)
    df = filter_rt_outliers(df)
    df = add_rt_response_columns(df)
    return df


def _apply_metric_maps(base_df: pd.DataFrame, metric_maps: dict[str, dict[int, float]]) -> pd.DataFrame:
    df = base_df.copy()
    for metric, sentence_values in metric_maps.items():
        df[metric] = df["sentence_id"].map(sentence_values)
    return df


def _run_selection_for_representatives(
    base_df: pd.DataFrame,
    models_cfg: dict,
    preprocess_cfg: dict,
    sentence_meta: list[dict],
    ckpt_dir: str | None,
    out_dir: Path,
    alpha: float,
) -> dict[str, dict[str, list[str]]]:
    selected_terms_by_family: dict[str, dict[str, list[str]]] = {"mlm": {}, "ntp": {}}
    metric_cache: dict[tuple[str, str], dict[str, dict[int, float]]] = {}

    for backbone_type, model_key in SELECTION_MODELS.items():
        model_hf_id = models_cfg["backbone"][backbone_type][model_key]
        metric_maps = _compute_metric_map(
            backbone_type,
            model_key,
            model_hf_id,
            preprocess_cfg,
            sentence_meta,
            ckpt_dir,
            models_cfg["caqe"],
        )
        metric_cache[(backbone_type, model_key)] = metric_maps
        df = _apply_metric_maps(base_df, metric_maps)

        lrt_frames = []
        for metric in metric_maps:
            selection = forward_select_lrt(
                df=df,
                response_col="log_rt_per_word",
                metric=metric,
                candidate_terms=_candidate_terms(metric),
                alpha=alpha,
            )
            selected_terms_by_family[backbone_type][metric] = selection.selected_terms
            lrt_frames.append(selection.lrt_table.assign(backbone=backbone_type, model=model_key))

        lrt_table = pd.concat(lrt_frames, ignore_index=True)
        lrt_path = out_dir / f"lrt_selection_{backbone_type}.csv"
        lrt_table.to_csv(lrt_path, index=False)
        print(f"Saved LRT selection table: {lrt_path}")

    return selected_terms_by_family, metric_cache


def _fit_family_models(
    backbone_type: str,
    models: dict[str, str],
    selected_terms: dict[str, list[str]],
    models_cfg: dict,
    base_df: pd.DataFrame,
    preprocess_cfg: dict,
    sentence_meta: list[dict],
    ckpt_dir: str | None,
    out_dir: Path,
    metric_cache: dict[tuple[str, str], dict[str, dict[int, float]]],
):
    rows = []

    for model_key, model_hf_id in models.items():
        metric_maps = metric_cache.get((backbone_type, model_key))
        if metric_maps is None:
            metric_maps = _compute_metric_map(
                backbone_type,
                model_key,
                model_hf_id,
                preprocess_cfg,
                sentence_meta,
                ckpt_dir,
                models_cfg["caqe"],
            )
        df = _apply_metric_maps(base_df, metric_maps)
        family_results = []
        for metric, terms in selected_terms.items():
            if metric not in metric_maps:
                continue
            try:
                usable_df = prepare_lmm_dataframe(df, "log_rt_per_word", terms)
                result = fit_lmm(usable_df, "log_rt_per_word", terms, reml=False)
            except ValueError:
                rows.append({
                    "backbone": backbone_type,
                    "model": model_key,
                    "metric": metric,
                    "selected_terms": " + ".join(terms),
                    "formula": f"log_rt_per_word ~ {' + '.join(terms)} + (1|subject) + (1|story)",
                    "usable_rows": 0,
                    "aic": float("nan"),
                    "bic": float("nan"),
                    "delta_bic": float("nan"),
                    "beta": float("nan"),
                    "z_value": float("nan"),
                    "p_theta": float("nan"),
                    "posterior_prob": float("nan"),
                    "is_best": False,
                })
                continue
            family_results.append((metric, terms, result))

        if not family_results:
            continue

        for metric, terms, result in family_results:
            summary = summarize_model_fit(metric, result, metric, float("nan"))
            summary.update({
                "backbone": backbone_type,
                "model": model_key,
                "selected_terms": " + ".join(terms),
                "usable_rows": int(result.nobs),
                "posterior_prob": float("nan"),
                "is_best": False,
            })
            rows.append(summary)

    table = pd.DataFrame(rows)
    finite_mask = table["bic"].notna()
    if finite_mask.any():
        best_bic = table.loc[finite_mask, "bic"].min()
        table.loc[finite_mask, "delta_bic"] = table.loc[finite_mask, "bic"] - best_bic
        finite_bics = table.loc[finite_mask, "bic"].tolist()
        posterior_probs = bic_posterior_probs_from_bics(finite_bics)
        table.loc[finite_mask, "posterior_prob"] = posterior_probs
        table.loc[finite_mask, "is_best"] = table.loc[finite_mask, "bic"] == best_bic

    table = table.sort_values(["bic", "model"], na_position="last", ignore_index=True)
    out_path = out_dir / f"final_model_fits_{backbone_type}.csv"
    table.to_csv(out_path, index=False)
    print(f"Saved final model table: {out_path}")
    return table
def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models_cfg, preprocess_cfg = _load_configs()
    tokens = load_stories(args.stories)
    rts_raw = load_rts(args.rts)
    sentence_meta = build_sentence_meta(tokens)
    base_df = _prepare_base_dataframe(sentence_meta, rts_raw)
    print(
        f"Loaded {len(sentence_meta)} sentences and {len(base_df)} subject-sentence rows "
        f"after RT filtering"
    )

    selected_terms_by_family, metric_cache = _run_selection_for_representatives(
        base_df=base_df,
        models_cfg=models_cfg,
        preprocess_cfg=preprocess_cfg,
        sentence_meta=sentence_meta,
        ckpt_dir=args.ckpt_dir,
        out_dir=out_dir,
        alpha=args.selection_alpha,
    )

    all_tables = []
    for backbone_type, models in models_cfg["backbone"].items():
        table = _fit_family_models(
            backbone_type=backbone_type,
            models=models,
            selected_terms=selected_terms_by_family[backbone_type],
            models_cfg=models_cfg,
            base_df=base_df,
            preprocess_cfg=preprocess_cfg,
            sentence_meta=sentence_meta,
            ckpt_dir=args.ckpt_dir,
            out_dir=out_dir,
            metric_cache=metric_cache,
        )
        all_tables.append(table)

    combined = pd.concat(all_tables, ignore_index=True)
    combined_path = out_dir / "final_model_fits_all.csv"
    combined.to_csv(combined_path, index=False)
    print(f"Saved combined final model table: {combined_path}")
    print("\nTop models by BIC:")
    print(combined.sort_values("bic").groupby(["backbone", "model"]).head(1).to_string(index=False))


if __name__ == "__main__":
    main()
