"""Step 2 — Baseline Ridge encoding accuracy on the held-out season (input to Figs. 1, 4, 5).

--ridge official : the Algonauts 2025 baseline models (data/trained_encoding_models/).
                   NOTE: per the Algonauts tutorial these were fit on Friends s1-s6 +
                   Movie10, i.e. they have seen season 6. This is what the paper used.
--ridge clean    : RidgeCV fit here on Friends s1-s5 + Movie10 only.

Outputs (results/<variant>/ridge/sub-XX/): r.npy, r2.npy (per-parcel Pearson r and R^2 on s06)
"""
import _bootstrap  # noqa: F401

import os

import numpy as np

from algonauts_2025.config import MOVIES_TEST, MOVIES_TRAIN, build_parser, resolve, save_json
from algonauts_2025.data import align_features_and_fmri_samples, load_fmri, load_stimulus_features
from algonauts_2025.metrics import parcelwise_pearson, parcelwise_r2
from algonauts_2025.ridge import load_ridge, official_model_path, train_clean_ridge


def main():
    cfg = resolve(build_parser(__doc__).parse_args())
    features = load_stimulus_features(cfg.data_dir, "all")
    summary = {}
    for s in cfg.subjects:
        out_dir = cfg.out("ridge", f"sub-{s:02d}")
        if os.path.exists(os.path.join(out_dir, "r.npy")) and not cfg.force:
            print(f"sub-{s:02d}: cached")
            summary[f"sub-{s:02d}"] = float(np.load(os.path.join(out_dir, "r.npy")).mean())
            continue
        fmri = load_fmri(cfg.data_dir, s)
        X_te, y_te = align_features_and_fmri_samples(features, fmri, cfg.hrf_delay, MOVIES_TEST)
        if cfg.ridge == "official":
            model = load_ridge(official_model_path(cfg.data_dir, s))
        else:
            X_tr, y_tr = align_features_and_fmri_samples(features, fmri, cfg.hrf_delay, MOVIES_TRAIN)
            print(f"sub-{s:02d}: fitting RidgeCV on {X_tr.shape}")
            model = train_clean_ridge(X_tr, y_tr, os.path.join(out_dir, "ridge_clean_weights.npy"))
            del X_tr, y_tr
        y_pred = model.predict(X_te).astype(np.float32)
        r = parcelwise_pearson(y_te, y_pred)
        np.save(os.path.join(out_dir, "r.npy"), r)
        np.save(os.path.join(out_dir, "r2.npy"), parcelwise_r2(y_te, y_pred).astype(np.float32))
        summary[f"sub-{s:02d}"] = float(r.mean())
        print(f"sub-{s:02d}: mean r on s06 = {r.mean():.4f}")
    save_json(cfg.out("ridge", "summary_mean_r.json"), summary)


if __name__ == "__main__":
    main()
