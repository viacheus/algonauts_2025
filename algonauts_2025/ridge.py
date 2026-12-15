"""Baseline Ridge encoding models used for the ablation analyses (Figs. 1, 4, 5)."""
from __future__ import annotations

import os

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV

# Alpha grid of the Algonauts 2025 baseline.
ALPHAS = np.array([1e6, 1e5, 1e4, 1e3, 1e2, 10, 1, 0.5, 0.1, 0.01])


def official_model_path(data_dir: str, subject: int) -> str:
    return os.path.join(data_dir, "trained_encoding_models",
                        f"trained_encoding_model_sub-0{subject}_modality-all.npy")


def load_ridge(path: str) -> Ridge:
    """Load Ridge weights stored as a dict (coef_, intercept_, n_features_in_)."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. The official baseline models are part of the Algonauts 2025 "
            "tutorial data (folder 'trained_encoding_models'); see README, or run with "
            "'--ridge clean' to train a leakage-free RidgeCV instead.")
    w = np.load(path, allow_pickle=True).item()
    model = Ridge()
    model.coef_ = w["coef_"]
    model.intercept_ = w["intercept_"]
    model.n_features_in_ = w["n_features_in_"]
    return model


def train_clean_ridge(X_train: np.ndarray, y_train: np.ndarray, out_path: str) -> Ridge:
    """RidgeCV (efficient LOO, per-parcel alpha) on the training split only."""
    model = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(X_train, y_train)
    np.save(out_path, {"coef_": model.coef_, "intercept_": model.intercept_,
                       "n_features_in_": model.n_features_in_, "alpha_": model.alpha_})
    return load_ridge(out_path)
