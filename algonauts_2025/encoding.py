"""Train / evaluate BandRidge encoding models on a parcel subset (shared by steps 6, 7, 11, 12)."""
from __future__ import annotations

import os

import numpy as np

from .atlas import parcel_network_labels
from .band_ridge import fit_predict
from .config import MOVIES_TEST, MOVIES_TRAIN, N_PARCELS, Config, save_json
from .data import load_fmri, load_train_test
from .metrics import parcelwise_pearson

_FMRI_CACHE: dict = {}
_DATA_CACHE: dict = {}


def _data(cfg: Config, subject: int, modality: str, hrf_delay: int):
    key = (subject, modality, hrf_delay)
    if key not in _DATA_CACHE:
        _DATA_CACHE.clear()  # keep only the most recent design matrix in memory
        if subject not in _FMRI_CACHE:
            _FMRI_CACHE.clear()
            _FMRI_CACHE[subject] = load_fmri(cfg.data_dir, subject)
        _DATA_CACHE[key] = load_train_test(cfg.data_dir, subject, modality, hrf_delay,
                                           MOVIES_TRAIN, MOVIES_TEST, fmri=_FMRI_CACHE[subject])
    return _DATA_CACHE[key]


def run_bandridge(cfg: Config, subject: int, modality: str = "all", parcels=None, tag: str = "all_parcels",
                  hrf_delay: int | None = None, predict_train: bool = False) -> dict:
    """Fit BandRidge for ``subject``/``modality`` on the given parcels and return per-parcel r.

    Results are cached in results/<variant>/bandridge/sub-XX/hrfH/<modality>/<tag>/.
    Returned arrays are aligned with ``parcels`` (default: all 1000 parcels).
    """
    hrf = cfg.hrf_delay if hrf_delay is None else hrf_delay
    parcels = np.arange(N_PARCELS) if parcels is None else np.asarray(parcels)
    out_dir = cfg.out("bandridge", f"sub-{subject:02d}", f"hrf{hrf}", modality, tag)
    r_path, rt_path = os.path.join(out_dir, "r_test.npy"), os.path.join(out_dir, "r_train.npy")
    have = os.path.exists(r_path) and (not predict_train or os.path.exists(rt_path))
    if have and not cfg.force:
        out = {"r_test": np.load(r_path)}
        if predict_train:
            out["r_train"] = np.load(rt_path)
        return out

    print(f"[bandridge] sub-{subject:02d} modality={modality} tag={tag} |parcels|={len(parcels)} hrf={hrf}")
    X_tr, y_tr, X_te, y_te = _data(cfg, subject, modality, hrf)
    labels = parcel_network_labels(cfg.data_dir)[parcels] if cfg.bands == "networks17" else None
    res = fit_predict(X_tr, y_tr[:, parcels], X_te, y_te[:, parcels], out_dir, bands=cfg.bands,
                      network_labels=labels, device=cfg.device, seed=cfg.seed, force=cfg.force,
                      predict_train=predict_train)
    out = {"r_test": parcelwise_pearson(y_te[:, parcels], res["y_pred"])}
    np.save(r_path, out["r_test"])
    np.save(os.path.join(out_dir, "parcels.npy"), parcels.astype(np.int32))
    if predict_train:
        out["r_train"] = parcelwise_pearson(y_tr[:, parcels], res["y_pred_train"])
        np.save(rt_path, out["r_train"])
    save_json(os.path.join(out_dir, "metrics.json"), {"mean_r_test": float(out["r_test"].mean()),
                                                      "n_parcels": int(len(parcels)), **res["info"]})
    return out
