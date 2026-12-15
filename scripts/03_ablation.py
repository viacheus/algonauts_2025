"""Step 3 — Strength-based ablation curves (Fig. 4) and FC-threshold robustness (Fig. 1).

For every subject (and 'all' = average over subjects) and both strength definitions
(Pearson / Spearman FC), builds Top/Bottom x Keep/Drop curves for k = 50, 100, ..., 1000
with a null band from 100 random masks per k.

Outputs (results/<variant>/ablation/ and figures/):
  figures/fig4_ablation_spearman_sub-01.png   (the paper shows Spearman strength, sub-01)
  ablation/<sub>/ablation_{pearson,spearman}.png + .json
  figures/fig1_fc_threshold_robustness_sub-01.png
"""
import _bootstrap  # noqa: F401

import os
import shutil

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from algonauts_2025.ablation import ablation_curves, plot_ablation_panels  # noqa: E402
from algonauts_2025.config import MAIN_SUBJECT, build_parser, resolve, save_json  # noqa: E402

PANELS = [("Top — Keep-only", "top_keep"), ("Top — Drop-mask", "top_drop"),
          ("Bottom — Keep-only", "bot_keep"), ("Bottom — Drop-mask", "bot_drop")]


def plot_thresholds(curves: dict, out_path: str, title: str):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    for ax, (ttl, key) in zip(axes.ravel(), PANELS):
        for label, c in curves.items():
            ax.plot(c["sizes"], c[key + "_r"], label=label)
        ax.set_title(ttl)
        ax.set_ylabel("Mean R")
        ax.grid(True, ls=":", alpha=0.5)
        ax.set_xticks(c["sizes"])
        for lab in ax.get_xticklabels():
            lab.set_rotation(90)
    for ax in axes[-1]:
        ax.set_xlabel("Numbers of parcels in mask (k)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(title, y=0.995)
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.965))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    cfg = resolve(build_parser(__doc__).parse_args())
    load = lambda *p: np.load(os.path.join(cfg.results_dir, *p))  # noqa: E731
    rs, r2s, strengths = [], [], {"pearson": [], "spearman": []}
    targets = []
    for s in cfg.subjects:
        tag = f"sub-{s:02d}"
        r, r2 = load("ridge", tag, "r.npy"), load("ridge", tag, "r2.npy")
        st = {m: load("fc", tag, f"strength_{m}.npy") for m in strengths}
        rs.append(r)
        r2s.append(r2)
        for m in strengths:
            strengths[m].append(st[m])
        targets.append((tag, r, r2, st))
    if len(cfg.subjects) > 1:
        targets.append(("all", np.mean(rs, 0), np.mean(r2s, 0),
                        {m: np.mean(v, 0) for m, v in strengths.items()}))

    for tag, r, r2, st in targets:
        for method, strength in st.items():
            c = ablation_curves(strength, r, r2, step=50, num_null=100, seed=42)
            out = cfg.out("ablation", tag, f"ablation_{method}.png")
            plot_ablation_panels(c, out, f"Ablation by node strength (Season 6) — "
                                         f"{method.capitalize()} strength ({tag})")
            save_json(out.replace(".png", ".json"), {k: v for k, v in c.items() if not k.startswith("null")})
            if tag == f"sub-{MAIN_SUBJECT:02d}" and method == "spearman":
                shutil.copy(out, cfg.out("figures", f"fig4_ablation_spearman_{tag}.png"))

    # Fig. 1: robustness of the Pearson-strength curves to zeroing weak FC values.
    for tag, r, r2, _ in targets:
        if tag == "all":
            continue
        curves = {"baseline (no threshold)": ablation_curves(load("fc", tag, "strength_pearson.npy"), r,
                                                             num_null=0)}
        for pct in (80, 90, 95):
            curves[f"pct_0p{pct}"] = ablation_curves(load("fc", tag, f"strength_pearson_p{pct}.npy"), r,
                                                     num_null=0)
        out = cfg.out("ablation", tag, "fc_threshold_robustness.png")
        plot_thresholds(curves, out, f"Mean R curves: baseline vs percentile thresholds ({tag})")
        if tag == f"sub-{MAIN_SUBJECT:02d}":
            shutil.copy(out, cfg.out("figures", f"fig1_fc_threshold_robustness_{tag}.png"))


if __name__ == "__main__":
    main()
