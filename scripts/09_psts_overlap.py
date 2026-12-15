"""Step 9 — Overlap of the supramodal core with the classical pSTS audiovisual ROI (Fig. 7, Table 2).

pSTS MNI coordinates (±50, -52, 8) are mapped to Schaefer-1000 parcels as the 5 parcels
with the nearest centroid (subject-specific segmentation of sub-01) -> ROI (10 parcels).
GROUP = S_sup ∩ S_FC (step 8). Overlap statistics: 2x2 table, Fisher's exact test
(two-sided), hypergeometric right tail, permutation test (10,000 random sets of the same
sizes), Jaccard / precision (|ROI∩GROUP|/|GROUP|) / recall (|ROI∩GROUP|/|ROI|).

Outputs: figures/fig7_psts_overlap.png, psts/table2.json, psts/table2.csv
"""
import _bootstrap  # noqa: F401

import os

import numpy as np
from scipy.stats import fisher_exact, hypergeom

from algonauts_2025.atlas import parcel_centroids
from algonauts_2025.config import MAIN_SUBJECT, N_PARCELS, build_parser, resolve, save_json
from algonauts_2025.data import atlas_nifti_path
from algonauts_2025.plots import plot_parcel_layers

PSTS_COORDS = [(-50.0, -52.0, 8.0), (50.0, -52.0, 8.0)]
TOP_K = 5
N_PERM = 10_000


def main():
    p = build_parser(__doc__)
    p.add_argument("--perm-seed", type=int, default=0)
    args = p.parse_args()
    cfg = resolve(args)
    atlas = atlas_nifti_path(cfg.data_dir, MAIN_SUBJECT)
    cents = parcel_centroids(atlas, N_PARCELS)
    valid = np.where(np.isfinite(cents[:, 0]))[0]
    roi = set()
    mapping = []
    for c in PSTS_COORDS:
        d = np.linalg.norm(cents[valid] - np.array(c), axis=1)
        nearest = valid[np.argsort(d)[:TOP_K]]
        roi.update(nearest.tolist())
        mapping.append({"mni": c, "parcels_0based": nearest.tolist(),
                        "dist_mm": np.sort(d)[:TOP_K].round(2).tolist()})
    roi = np.array(sorted(roi))
    group = np.load(os.path.join(cfg.results_dir, "cores", "s_sup_and_s_fc_indices.npy"))
    inter = np.intersect1d(roi, group)

    a = len(inter)
    b = len(roi) - a
    c = len(group) - a
    d = N_PARCELS - a - b - c
    _, p_fisher = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    p_hyper = float(hypergeom.sf(a - 1, N_PARCELS, len(group), len(roi)))
    rng = np.random.default_rng(args.perm_seed)
    null = np.array([len(np.intersect1d(rng.choice(N_PARCELS, len(roi), replace=False),
                                        rng.choice(N_PARCELS, len(group), replace=False)))
                     for _ in range(N_PERM)])
    p_perm = float((np.sum(null >= a) + 1) / (N_PERM + 1))
    res = {
        "roi_mapping": mapping, "roi": roi.tolist(), "intersection": inter.tolist(),
        "table": {"ROI": {"GROUP": a, "not GROUP": b, "all": a + b},
                  "not ROI": {"GROUP": c, "not GROUP": d, "all": c + d}},
        "size_roi": len(roi), "size_group": len(group), "overlap": a,
        "jaccard": a / len(np.union1d(roi, group)), "precision": a / len(group), "recall": a / len(roi),
        "p_fisher_two_sided": float(p_fisher), "p_hypergeom_right_tail": p_hyper,
        "p_permutation": p_perm, "n_permutations": N_PERM,
    }
    save_json(cfg.out("psts", "table2.json"), res)
    with open(cfg.out("psts", "table2.csv"), "w") as f:
        f.write(",GROUP,not GROUP,all\n")
        f.write(f"ROI,{a},{b},{a + b}\nnot ROI,{c},{d},{c + d}\n")
    print(f"|ROI|={len(roi)} |GROUP|={len(group)} overlap={a} Jaccard={res['jaccard']:.4f} "
          f"precision={res['precision']:.4f} recall={res['recall']:.2f}\n"
          f"Fisher p={p_fisher:.3g}  hypergeom p={p_hyper:.3g}  permutation p={p_perm:.3g}")

    plot_parcel_layers([(group, (0.12, 0.47, 0.71, 0.8), "S_sup"), (roi, (0.89, 0.10, 0.11, 0.8), "pSTS"),
                        (inter, (1.0, 0.5, 0.0, 0.9), "Overlap")], atlas,
                       cfg.out("figures", "fig7_psts_overlap.png"),
                       "ROI to Schaefer mapping — S_mod ∩ top 250 FC (blue), ROI (red), overlap (orange)",
                       threshold=0.1)


if __name__ == "__main__":
    main()
