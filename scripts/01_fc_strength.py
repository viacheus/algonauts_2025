"""Step 1 — FC matrices and absolute-FC parcel strength (Methods; Fig. 3A).

Outputs (results/<variant>/fc/):
  sub-XX/strength_{pearson,spearman}.npy     strength_i = sum_{j!=i} |FC_ij|
  sub-XX/strength_pearson_p{80,90,95}.npy    strengths after zeroing weak FC (Fig. 1)
  all/strength_{pearson,spearman}.npy        average over subjects
  fig3A_fc_matrix_sub-01.png                 parcel-wise FC matrix
"""
import _bootstrap  # noqa: F401

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from algonauts_2025.config import MAIN_SUBJECT, build_parser, resolve  # noqa: E402
from algonauts_2025.data import load_fmri  # noqa: E402
from algonauts_2025.fc import fc_matrix, fmri_timeseries, node_strength  # noqa: E402

PERCENTILES = (80, 90, 95)


def plot_fc(fc, out_path, title):
    vmax = float(np.nanmax(np.abs(fc)))
    plt.figure(figsize=(12, 10))
    sns.heatmap(fc, xticklabels=False, yticklabels=False, cmap="coolwarm", vmin=-vmax, vmax=vmax,
                center=0.0, square=True, cbar_kws={"label": "Correlation"})
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    cfg = resolve(build_parser(__doc__).parse_args())
    per_method = {"pearson": [], "spearman": []}
    for s in cfg.subjects:
        sub_dir = cfg.out("fc", f"sub-{s:02d}")
        ts = fmri_timeseries(load_fmri(cfg.data_dir, s), cfg.fc_split)
        print(f"sub-{s:02d}: FC from {ts.shape[0]} TRs (split={cfg.fc_split})")
        for method in per_method:
            path = os.path.join(sub_dir, f"strength_{method}.npy")
            if os.path.exists(path) and not cfg.force:
                per_method[method].append(np.load(path))
                continue
            fc = fc_matrix(ts, method)
            strength = node_strength(fc)
            np.save(path, strength)
            per_method[method].append(strength)
            if method == "pearson":
                for pct in PERCENTILES:
                    np.save(os.path.join(sub_dir, f"strength_pearson_p{pct}.npy"), node_strength(fc, pct))
                if s == MAIN_SUBJECT:
                    plot_fc(fc, cfg.out("figures", f"fig3A_fc_matrix_sub-{s:02d}.png"),
                            f"Parcel-wise FC (subject {s:02d})")
            del fc
    all_dir = cfg.out("fc", "all")
    for method, vals in per_method.items():
        np.save(os.path.join(all_dir, f"strength_{method}.npy"), np.mean(np.stack(vals), axis=0).astype(np.float32))
    print("done")


if __name__ == "__main__":
    main()
