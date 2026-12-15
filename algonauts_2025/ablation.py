"""Strength-based parcel ablation curves R(k) with a random-mask null (Fig. 4)."""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CURVES = ("top_keep", "top_drop", "bot_keep", "bot_drop")


def ablation_curves(strengths: np.ndarray, r: np.ndarray, r2: np.ndarray | None = None,
                    step: int = 50, num_null: int = 100, seed: int = 42) -> dict:
    """Mean score over parcels kept by each masking regime, for k = step, 2*step, ..., P.

    top_keep: k strongest; top_drop: all but the k strongest;
    bot_keep: k weakest;   bot_drop: all but the k weakest.
    Null: ``num_null`` random masks of size k (keep) and their complements (drop).
    """
    P = len(r)
    r2 = np.zeros(P) if r2 is None else r2
    desc, asc = np.argsort(-strengths), np.argsort(strengths)
    sizes = list(range(step, P + 1, step))
    rng = np.random.default_rng(seed)
    out = {"sizes": sizes}
    for name in CURVES:
        out[name + "_r"], out[name + "_r2"] = [], []
    out["null_keep_r"], out["null_drop_r"] = [], []

    def mean(v, idx):
        return float(np.mean(v[idx])) if len(idx) else float("nan")

    for k in sizes:
        sets = {
            "top_keep": desc[:k], "top_drop": np.setdiff1d(np.arange(P), desc[:k]),
            "bot_keep": asc[:k], "bot_drop": np.setdiff1d(np.arange(P), asc[:k]),
        }
        for name, idx in sets.items():
            out[name + "_r"].append(mean(r, idx))
            out[name + "_r2"].append(mean(r2, idx))
        nk, nd = [], []
        for _ in range(num_null):
            mask = rng.choice(P, size=k, replace=False)
            nk.append(mean(r, mask))
            nd.append(mean(r, np.setdiff1d(np.arange(P), mask)))
        out["null_keep_r"].append(nk)
        out["null_drop_r"].append(nd)
    return out


def plot_ablation_panels(c: dict, out_path: str, title: str):
    """2x2 panel figure (Fig. 4): mean R, mean R^2, null 95% band and null median."""
    sizes = c["sizes"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    panels = [("Top — Keep-only", "top_keep", "null_keep_r"), ("Top — Drop-mask", "top_drop", "null_drop_r"),
              ("Bottom — Keep-only", "bot_keep", "null_keep_r"), ("Bottom — Drop-mask", "bot_drop", "null_drop_r")]
    for ax, (ttl, key, null_key) in zip(axes.ravel(), panels):
        ax.plot(sizes, c[key + "_r"], label="Mean R", color="tab:blue", marker="o", markersize=3)
        ax.plot(sizes, c[key + "_r2"], label="Mean R^2", color="tab:orange", ls="--", marker="o", markersize=3)
        null = [np.asarray(v, float) for v in c[null_key]]
        null = [v[np.isfinite(v)] for v in null]
        lo = [np.percentile(v, 2.5) if v.size else np.nan for v in null]
        hi = [np.percentile(v, 97.5) if v.size else np.nan for v in null]
        med = [np.median(v) if v.size else np.nan for v in null]
        ax.fill_between(sizes, lo, hi, color="gray", alpha=0.2, label="Null 95% (R)")
        ax.plot(sizes, med, color="gray", ls=":", label="Null median (R)")
        ax.set_title(ttl)
        ax.set_ylabel("Score")
        ax.grid(True, ls=":", alpha=0.5)
        ax.set_xticks(sizes)
        ax.set_xlim(sizes[0], sizes[-1])
        for lab in ax.get_xticklabels():
            lab.set_rotation(90)
            lab.set_fontsize(8)
    for ax in axes[-1]:
        ax.set_xlabel("Numbers of parcels in mask (k)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(title, y=0.995)
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.965))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
