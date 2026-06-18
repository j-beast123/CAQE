from __future__ import annotations

from dataclasses import dataclass
from math import exp

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2
from numpy.linalg import LinAlgError


@dataclass
class SelectionResult:
    metric: str
    selected_terms: list[str]
    lrt_table: pd.DataFrame
    bic_table: pd.DataFrame


def fit_lmm(
    df: pd.DataFrame,
    response_col: str,
    fixed_terms: list[str],
    reml: bool = False,
):
    """Fits a mixed-effects model with subject and story random intercepts."""
    df = prepare_lmm_dataframe(df, response_col, fixed_terms)
    rhs = " + ".join(fixed_terms) if fixed_terms else "1"
    formula = f"{response_col} ~ {rhs}"
    model = smf.mixedlm(
        formula,
        data=df,
        groups=df["subject"],
        vc_formula={"story_id": "0 + C(story_id)"},
    )
    return model.fit(reml=reml, method="lbfgs")


def prepare_lmm_dataframe(
    df: pd.DataFrame,
    response_col: str,
    fixed_terms: list[str],
) -> pd.DataFrame:
    """Drops rows with missing values in the response/fixed-effect columns."""
    needed = {response_col, "subject", "story_id"}
    for term in fixed_terms:
        needed.update(part.strip() for part in term.split(":"))
    cleaned = df.dropna(subset=sorted(needed)).copy()
    if cleaned.empty:
        raise ValueError("No usable rows remain after dropping missing values for LMM fit.")
    return cleaned


def lrt_compare(smaller_result, larger_result) -> tuple[float, int, float]:
    """Likelihood-ratio test for nested models fit by ML."""
    lr_stat = 2.0 * (larger_result.llf - smaller_result.llf)
    df_diff = int(larger_result.df_modelwc - smaller_result.df_modelwc)
    p_value = chi2.sf(lr_stat, df_diff) if df_diff > 0 else float("nan")
    return lr_stat, df_diff, p_value


def _bic_posterior_probs(bic_values: list[float]) -> list[float]:
    finite = [bic for bic in bic_values if np.isfinite(bic)]
    if not finite:
        return [float("nan")] * len(bic_values)
    best_bic = min(finite)
    weights = [exp(-0.5 * (bic - best_bic)) if np.isfinite(bic) else 0.0 for bic in bic_values]
    total = sum(weights)
    return [weight / total if total > 0 else float("nan") for weight in weights]


def bic_posterior_probs_from_results(results: list) -> list[float]:
    """Computes BIC-based posterior model probabilities from fitted results."""
    return _bic_posterior_probs([result.bic for result in results])


def bic_posterior_probs_from_bics(bic_values: list[float]) -> list[float]:
    """Computes BIC-based posterior model probabilities from raw BIC values."""
    return _bic_posterior_probs(bic_values)


def forward_select_lrt(
    df: pd.DataFrame,
    response_col: str,
    metric: str,
    candidate_terms: list[str],
    alpha: float = 0.05,
) -> SelectionResult:
    """Performs forward selection over fixed effects using ML LRTs."""
    selected_terms = [metric]
    current_result = fit_lmm(df, response_col, selected_terms, reml=False)
    lrt_rows = []
    bic_rows = []
    remaining = candidate_terms.copy()
    step = 0

    while remaining:
        step += 1
        candidates = []
        for term in remaining:
            if not _can_add_term(term, selected_terms):
                continue
            terms = selected_terms + [term]
            try:
                result = fit_lmm(df, response_col, terms, reml=False)
            except (LinAlgError, ValueError):
                continue
            lr_stat, df_diff, p_value = lrt_compare(current_result, result)
            candidates.append((term, terms, result, lr_stat, df_diff, p_value))

        if not candidates:
            break

        step_best_bic = min(item[2].bic for item in candidates)
        best_term, best_terms, best_result, best_lr, best_df, best_p = min(
            candidates,
            key=lambda item: (np.inf if np.isnan(item[5]) else item[5], -item[3], item[0]),
        )

        posterior_probs = _bic_posterior_probs([item[2].bic for item in candidates])
        for (term, terms, result, lr_stat, df_diff, p_value), posterior_prob in zip(candidates, posterior_probs):
            row = {
                "metric": metric,
                "step": step,
                "candidate_term": term,
                "formula": _format_formula(response_col, terms),
                "lr_stat": lr_stat,
                "df_diff": df_diff,
                "p_value": p_value,
                "aic": result.aic,
                "bic": result.bic,
                "delta_bic": result.bic - step_best_bic,
                "posterior_prob": posterior_prob,
                "selected_this_step": term == best_term,
            }
            lrt_rows.append(row)
            bic_rows.append(row.copy())

        accepted = np.isfinite(best_p) and best_p < alpha
        if lrt_rows:
            lrt_rows[-len(candidates):] = [
                {
                    **row,
                    "accepted": accepted and row["candidate_term"] == best_term,
                }
                for row in lrt_rows[-len(candidates):]
            ]

        if not accepted:
            break

        selected_terms = best_terms
        current_result = best_result
        remaining.remove(best_term)

    return SelectionResult(
        metric=metric,
        selected_terms=selected_terms,
        lrt_table=pd.DataFrame(lrt_rows),
        bic_table=pd.DataFrame(bic_rows),
    )


def summarize_model_fit(
    metric: str,
    result,
    effect_name: str,
    best_bic: float,
) -> dict[str, float | str]:
    """Summarizes the focal coefficient for the final model table."""
    return {
        "metric": metric,
        "formula": result.model.formula,
        "aic": result.aic,
        "bic": result.bic,
        "delta_bic": result.bic - best_bic,
        "beta": result.params.get(effect_name, float("nan")),
        "z_value": result.tvalues.get(effect_name, float("nan")),
        "p_theta": result.pvalues.get(effect_name, float("nan")),
    }


def _format_formula(response_col: str, fixed_terms: list[str]) -> str:
    rhs = " + ".join(fixed_terms) if fixed_terms else "1"
    return f"{response_col} ~ {rhs} + (1|subject) + (1|story)"


def _can_add_term(term: str, selected_terms: list[str]) -> bool:
    if ":" not in term:
        return True
    _, main_effect = term.split(":", 1)
    return main_effect in selected_terms
