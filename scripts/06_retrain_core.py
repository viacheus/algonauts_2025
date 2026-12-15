"""Step 6 — Retraining on the FC core (Results: "Retraining on Core Parcels").

Trains BandRidge (all modalities, sub-01) on (1) all 1000 parcels, (2) S_FC (top-250),
(3) the top-100 parcels, and compares on the same parcels:

  delta_R_core = mean r(S_FC model on S_FC) - mean r(all-parcel model on S_FC)
                 -> the comparison described in the paper text
  delta_R_top100_vs_top250 = mean r(top-100 model) - mean r(S_FC model)
                 -> the published value dR = 0.049 (~16.5%) matches this difference
                    in the original reports (see README, "Known discrepancies").

Outputs: retrain_core/summary.json
"""
import _bootstrap  # noqa: F401

import os

import numpy as np

from algonauts_2025.config import MAIN_SUBJECT, build_parser, resolve, save_json
from algonauts_2025.encoding import run_bandridge


def main():
    p = build_parser(__doc__)
    p.set_defaults(subjects=str(MAIN_SUBJECT))
    cfg = resolve(p.parse_args())
    strength = np.load(os.path.join(cfg.results_dir, "fc", f"sub-{MAIN_SUBJECT:02d}", "strength_pearson.npy"))
    s_fc = np.load(os.path.join(cfg.results_dir, "cores", "s_fc_indices.npy"))
    top100 = np.argsort(-strength)[:100]
    summary = {}
    for s in cfg.subjects:
        r_all = run_bandridge(cfg, s, "all")["r_test"]
        r_core = run_bandridge(cfg, s, "all", s_fc, tag="s_fc_top250")["r_test"]
        r_100 = run_bandridge(cfg, s, "all", top100, tag="top100")["r_test"]
        all_on_core = float(r_all[s_fc].mean())
        core = float(r_core.mean())
        res = {
            "mean_r_all_model_all_parcels": float(r_all.mean()),
            "mean_r_all_model_on_s_fc": all_on_core,
            "mean_r_s_fc_model": core,
            "delta_R_core": core - all_on_core,
            "delta_R_core_percent": 100 * (core - all_on_core) / all_on_core,
            "mean_r_top100_model": float(r_100.mean()),
            "delta_R_top100_vs_top250": float(r_100.mean()) - core,
            "delta_R_top100_vs_top250_percent": 100 * (float(r_100.mean()) - core) / core,
        }
        summary[f"sub-{s:02d}"] = res
        print(f"sub-{s:02d}: " + ", ".join(f"{k}={v:.4f}" for k, v in res.items()))
    save_json(cfg.out("retrain_core", "summary.json"), summary)


if __name__ == "__main__":
    main()
