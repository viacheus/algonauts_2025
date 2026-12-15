"""Step 8 — Modality cores S_mod, enrichment in S_FC (Fig. 6A) and the supramodal core (Fig. 6B).

For each modality model, parcels are ranked by their r on the training split; R(K) is the
mean held-out r of the K top-ranked parcels (K = 50, 100, ..., 1000); the broken-stick
breakpoint of the SG-smoothed R(K) defines |S_mod|.

  fraction = |S_mod ∩ S_FC| / |S_mod|, fold = fraction / (250/1000),
  p = one-sided hypergeometric P[X >= |S_mod ∩ S_FC|], Benjamini-Hochberg FDR over 7 models.

S_sup = ∩ of the seven S_mod;  Fig. 6B shows S_sup ∩ S_FC.

Outputs: figures/fig6A_enrichment.png, figures/fig6B_s_sup_surface.png,
         cores/s_mod_<m>_indices.npy, cores/s_sup_indices.npy, cores/s_sup_and_s_fc_indices.npy,
         modality_cores/enrichment.json, modality_cores/curves.png
"""
import _bootstrap  # noqa: F401

import os

import numpy as np
from scipy.stats import hypergeom
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from algonauts_2025.config import (K_CORE, MAIN_SUBJECT, MODALITIES, N_PARCELS, build_parser,  # noqa: E402
                                   resolve, save_json)
from algonauts_2025.data import atlas_nifti_path  # noqa: E402
from algonauts_2025.plots import plot_parcel_layers  # noqa: E402
from algonauts_2025.tipping import analyse_curve, plot_fit_grid  # noqa: E402

STEP = 50


def bh_fdr(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out


def main():
    p = build_parser(__doc__)
    p.set_defaults(subjects=str(MAIN_SUBJECT))
    cfg = resolve(p.parse_args())
    s_fc = np.load(os.path.join(cfg.results_dir, "cores", "s_fc_indices.npy"))
    expected = K_CORE / N_PARCELS

    s_mod, rows, fits = {}, [], []
    for m in MODALITIES:
        r_tr, r_te = [], []
        for s in cfg.subjects:
            d = os.path.join(cfg.results_dir, "bandridge", f"sub-{s:02d}", f"hrf{cfg.hrf_delay}", m, "all_parcels")
            r_tr.append(np.load(os.path.join(d, "r_train.npy")))
            r_te.append(np.load(os.path.join(d, "r_test.npy")))
        order = np.argsort(-np.mean(r_tr, 0))
        r_test = np.mean(r_te, 0)[order]
        K = np.arange(STEP, N_PARCELS + 1, STEP)
        means = np.array([r_test[:k].mean() for k in K], dtype=np.float32)
        fit = analyse_curve(K, means)
        k_star = int(K[np.argmin(np.abs(K - round(fit["k_star"])))])
        s_mod[m] = order[:k_star].astype(np.int32)
        np.save(cfg.out("cores", f"s_mod_{m}_indices.npy"), s_mod[m])
        fits.append((f"{m}: |S_mod|={k_star}", fit))

        n, k = len(s_mod[m]), len(np.intersect1d(s_mod[m], s_fc))
        rows.append({"modality": m, "n_s_mod": n, "k_intersection": k, "fraction": k / n,
                     "fold_enrichment": (k / n) / expected,
                     "p_hypergeom": float(hypergeom.sf(k - 1, N_PARCELS, K_CORE, n))})
    for row, q in zip(rows, bh_fdr([r["p_hypergeom"] for r in rows])):
        row["q_fdr_bh"] = float(q)
    plot_fit_grid(fits, cfg.out("modality_cores", "curves.png"))

    # Fig. 6A
    plt.figure(figsize=(9, 5))
    bars = plt.bar([r["modality"] for r in rows], [100 * r["fraction"] for r in rows], color="tab:blue", alpha=0.85)
    for b, r in zip(bars, rows):
        lab_p = "p<0.01" if r["q_fdr_bh"] < 0.01 else f"p={r['q_fdr_bh']:.2g}"
        plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{r['fold_enrichment']:.2f}x\n{lab_p}",
                 ha="center", va="bottom", fontsize=9)
    plt.axhline(100 * expected, color="tab:gray", ls="--", lw=1.2, label=f"Expected ({100 * expected:.0f}%)")
    plt.ylim(0, 100)
    plt.ylabel(f"Fraction of S_mod in FC top-{K_CORE} (%)")
    plt.xlabel("Modality")
    plt.title(f"S_mod overlap with FC top {K_CORE}: fraction, fold-enrichment, and significance")
    plt.legend(loc="upper left")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(cfg.out("figures", "fig6A_enrichment.png"), dpi=300)
    plt.close()

    # Supramodal core
    s_sup = np.array(sorted(set.intersection(*[set(v.tolist()) for v in s_mod.values()])), dtype=np.int32)
    group = np.intersect1d(s_sup, s_fc).astype(np.int32)
    np.save(cfg.out("cores", "s_sup_indices.npy"), s_sup)
    np.save(cfg.out("cores", "s_sup_and_s_fc_indices.npy"), group)
    plot_parcel_layers([(group, "#1f77b4", "S_sup ∩ top-250 FC")], atlas_nifti_path(cfg.data_dir, MAIN_SUBJECT),
                       cfg.out("figures", "fig6B_s_sup_surface.png"),
                       f"Intersections of top {K_CORE} FC with S_mod (7 models)")
    save_json(cfg.out("modality_cores", "enrichment.json"),
              {"expected_fraction": expected, "results": rows, "n_s_sup": len(s_sup),
               "n_s_sup_and_s_fc": len(group)})
    for r in rows:
        print(f"{r['modality']:>3}: |S_mod|={r['n_s_mod']} frac={r['fraction']:.3f} "
              f"fold={r['fold_enrichment']:.2f} q={r['q_fdr_bh']:.2e}")
    print(f"|S_sup|={len(s_sup)}  |S_sup ∩ S_FC|={len(group)}")


if __name__ == "__main__":
    main()
