"""Step 4 — Piecewise ("broken-stick") breakpoints of the ablation curves (Fig. 5C-F) and S_FC.

Curves R(k) use Pearson strengths with a k-grid of 10. Top-Keep, Top-Drop and Bottom-Keep
are Savitzky-Golay smoothed; Bottom-Drop uses isotonic regression (+ light SG). The
breakpoint k* minimises the two-line SSE. The paper reports k* = 250 / 770 / 230 / 740
for sub-01 and defines the core S_FC as the top K_CORE = 250 parcels by FC strength.

Outputs: figures/fig5CF_broken_stick_sub-01.png, cores/s_fc_indices.npy,
         broken_stick/summary.json (k* for every subject and curve)
"""
import _bootstrap  # noqa: F401

import os
import shutil

import numpy as np

from algonauts_2025.ablation import ablation_curves
from algonauts_2025.config import K_CORE, MAIN_SUBJECT, build_parser, resolve, save_json
from algonauts_2025.tipping import analyse_curve, plot_fit_grid

CURVES = [("Pearson Top-Keep", "top_keep", False), ("Pearson Top-Drop", "top_drop", False),
          ("Pearson Bottom-Keep", "bot_keep", False), ("Pearson Bottom-Drop", "bot_drop", True)]


def main():
    cfg = resolve(build_parser(__doc__).parse_args())
    summary = {}
    for s in cfg.subjects:
        tag = f"sub-{s:02d}"
        r = np.load(os.path.join(cfg.results_dir, "ridge", tag, "r.npy"))
        strength = np.load(os.path.join(cfg.results_dir, "fc", tag, "strength_pearson.npy"))
        c = ablation_curves(strength, r, step=10, num_null=0)
        fits = []
        summary[tag] = {}
        for title, key, iso in CURVES:
            fit = analyse_curve(np.array(c["sizes"]), np.array(c[key + "_r"]), isotonic=iso)
            fits.append((title, fit))
            summary[tag][key] = {k: fit[k] for k in ("k_star", "r_at_k_star", "sse", "angle_deg")}
        out = cfg.out("broken_stick", f"broken_stick_{tag}.png")
        plot_fit_grid(fits, out)
        if s == MAIN_SUBJECT:
            shutil.copy(out, cfg.out("figures", f"fig5CF_broken_stick_{tag}.png"))
        print(tag, {k: v["k_star"] for k, v in summary[tag].items()})

    tk = [v["top_keep"]["k_star"] for v in summary.values()]
    summary["top_keep_k_star_median"] = float(np.median(tk))
    summary["K_CORE_used"] = K_CORE
    save_json(cfg.out("broken_stick", "summary.json"), summary)

    strength = np.load(os.path.join(cfg.results_dir, "fc", f"sub-{MAIN_SUBJECT:02d}", "strength_pearson.npy"))
    s_fc = np.argsort(-strength)[:K_CORE].astype(np.int32)
    np.save(cfg.out("cores", "s_fc_indices.npy"), s_fc)
    print(f"S_FC: top-{K_CORE} parcels by Pearson FC strength of sub-{MAIN_SUBJECT:02d} "
          f"(top-keep k* median over subjects = {summary['top_keep_k_star_median']:.0f})")


if __name__ == "__main__":
    main()
