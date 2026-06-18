import matplotlib.pyplot as plt


def plot_delta_p_violin(delta_p: dict[str, list[float]], out_path: str):
    methods = list(delta_p.keys())
    data = [delta_p[m] for m in methods]

    _, ax = plt.subplots(figsize=(10, 6))
    ax.violinplot(data, positions=range(len(methods)), showmedians=True)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.set_ylabel("Delta P = P(substitute|context) - P(original|context)")
    ax.set_title("CoInCo Delta P by Method")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def plot_lmm_results(summaries: dict[str, dict], out_path: str) -> None:
    """Plots fixed effect coefficients with 95% CIs per method."""
    methods = list(summaries.keys())
    coefs = [summaries[m]["coef"] for m in methods]
    lowers = [summaries[m]["ci_lower"] for m in methods]
    uppers = [summaries[m]["ci_upper"] for m in methods]

    y_pos = range(len(methods))
    xerr_lo = [c - lo for c, lo in zip(coefs, lowers)]
    xerr_hi = [hi - c for c, hi in zip(coefs, uppers)]

    _, ax = plt.subplots(figsize=(8, 4))
    ax.barh(y_pos, coefs, xerr=[xerr_lo, xerr_hi], align="center", alpha=0.7, capsize=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods)
    ax.axvline(0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Fixed effect coefficient (entropy -> RT)")
    ax.set_title("LMM: entropy -> sentence reading time")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")

