"""Step 5 — The FC core S_FC on the cortex (Fig. 5A) and its distribution across the
17 Schaefer networks (Fig. 5B: % of each network's parcels that fall in the core).

Outputs: figures/fig5A_s_fc_surface.png, figures/fig5B_core_networks.png, cores/s_fc_networks.json
"""
import _bootstrap  # noqa: F401

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from algonauts_2025.atlas import network_groups  # noqa: E402
from algonauts_2025.config import K_CORE, MAIN_SUBJECT, N_PARCELS, build_parser, resolve, save_json  # noqa: E402
from algonauts_2025.data import atlas_nifti_path  # noqa: E402
from algonauts_2025.plots import plot_parcel_values  # noqa: E402


def main():
    cfg = resolve(build_parser(__doc__).parse_args())
    s_fc = np.load(os.path.join(cfg.results_dir, "cores", "s_fc_indices.npy"))

    vec = np.zeros(N_PARCELS)
    vec[s_fc] = 1.0
    plot_parcel_values(vec, atlas_nifti_path(cfg.data_dir, MAIN_SUBJECT),
                       cfg.out("figures", "fig5A_s_fc_surface.png"), f"Top {K_CORE} — Top-Keep")

    groups = network_groups(cfg.data_dir)
    core = set(s_fc.tolist())
    frac = {net: sum(i in core for i in idx) / len(idx) for net, idx in groups.items()}
    count = {net: sum(i in core for i in idx) for net, idx in groups.items()}
    names = sorted(frac)
    plt.figure(figsize=(12, 5))
    plt.bar(names, [frac[n] * 100 for n in names], color="tab:blue", alpha=0.8)
    plt.ylabel("Fraction of group in core (%)")
    plt.title(f"Core distribution across networks (top {K_CORE})")
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", ls=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(cfg.out("figures", "fig5B_core_networks.png"), dpi=200)
    plt.close()
    save_json(cfg.out("cores", "s_fc_networks.json"), {"fraction_of_network_in_core": frac,
                                                       "count_in_core": count})


if __name__ == "__main__":
    main()
