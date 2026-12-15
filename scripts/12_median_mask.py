"""Step 12 — Prior-work comparison (Fig. 3B): all parcels vs the above-median-FC mask.

Two all-modality BandRidge models (sub-01): one trained on all 1000 parcels and one trained only
on parcels whose FC strength is above the median. For every Schaefer-17 network the mean
(± std) held-out r over the *filtered* parcels is compared. Fig. 3B is reproduced from the
earlier CCN 2025 abstract (Fokin & Sherafati, 2025), whose code is not part of this archive;
this script re-implements the comparison with the encoder used in this paper, so the exact
values (e.g. the +45.4% improvement) may differ.

Outputs: figures/fig3B_median_mask.png, median_mask/summary.json
"""
import _bootstrap  # noqa: F401

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from algonauts_2025.atlas import parcel_network_labels  # noqa: E402
from algonauts_2025.config import MAIN_SUBJECT, build_parser, resolve, save_json  # noqa: E402
from algonauts_2025.encoding import run_bandridge  # noqa: E402


def main():
    p = build_parser(__doc__)
    p.set_defaults(subjects=str(MAIN_SUBJECT))
    cfg = resolve(p.parse_args())
    s = cfg.subjects[0]
    strength = np.load(os.path.join(cfg.results_dir, "fc", f"sub-{s:02d}", "strength_pearson.npy"))
    mask = np.where(strength > np.median(strength))[0]
    r_all = run_bandridge(cfg, s, "all")["r_test"][mask]
    r_filt = run_bandridge(cfg, s, "all", mask, tag="median_mask")["r_test"]
    nets = parcel_network_labels(cfg.data_dir)[mask]

    rows = []
    for net in sorted(set(nets)):
        sel = nets == net
        rows.append({"network": net, "n": int(sel.sum()),
                     "all_mean": float(r_all[sel].mean()), "all_std": float(r_all[sel].std()),
                     "filtered_mean": float(r_filt[sel].mean()), "filtered_std": float(r_filt[sel].std())})
    rows.sort(key=lambda r: r["filtered_mean"])
    overall = {"mean_r_all_model_on_mask": float(r_all.mean()), "mean_r_filtered_model": float(r_filt.mean())}
    overall["improvement_percent"] = 100 * (overall["mean_r_filtered_model"] / overall["mean_r_all_model_on_mask"] - 1)
    save_json(cfg.out("median_mask", "summary.json"), {"overall": overall, "per_network": rows})
    print(overall)

    x = np.arange(len(rows))
    plt.figure(figsize=(12, 5))
    plt.bar(x - 0.2, [r["all_mean"] for r in rows], 0.4, yerr=[r["all_std"] for r in rows], capsize=3,
            color="#2ca02c", alpha=0.8, label="All Parcels")
    plt.bar(x + 0.2, [r["filtered_mean"] for r in rows], 0.4, yerr=[r["filtered_std"] for r in rows], capsize=3,
            color="#1f77b4", alpha=0.8, label="Filtered Parcels")
    plt.xticks(x, [r["network"] for r in rows], rotation=45, ha="right")
    plt.ylabel("Pearson Correlation (R)")
    plt.title("Model Performance Comparison (All vs Filtered Parcels)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(cfg.out("figures", "fig3B_median_mask.png"), dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
