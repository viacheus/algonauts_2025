"""Loading of Algonauts 2025 fMRI responses and stimulus features, and their alignment."""
from __future__ import annotations

import os

import h5py
import numpy as np

from .config import EXCLUDED_SAMPLES_END, EXCLUDED_SAMPLES_START, STIMULUS_WINDOW

FEATURE_KEYS = {"visual", "audio", "language"}

# Modality code -> ordered list of feature families. The order defines the column
# order of the design matrix and is kept identical to the original analysis code.
MODALITY_FEATURES = {
    "a": ["audio"],
    "v": ["visual"],
    "l": ["language"],
    "av": ["audio", "visual"],
    "al": ["audio", "language"],
    "vl": ["visual", "language"],
    "all": ["visual", "audio", "language"],
}


def fmri_path(data_dir: str, subject: int, task: str) -> str:
    if task == "friends":
        fname = (f"sub-0{subject}_task-friends_space-MNI152NLin2009cAsym_atlas-Schaefer18_"
                 f"parcel-1000Par7Net_desc-s123456_bold.h5")
    else:
        fname = (f"sub-0{subject}_task-movie10_space-MNI152NLin2009cAsym_atlas-Schaefer18_"
                 f"parcel-1000Par7Net_bold.h5")
    return os.path.join(data_dir, "fmri", f"sub-0{subject}", "func", fname)


def atlas_nifti_path(data_dir: str, subject: int) -> str:
    """Subject-specific Schaefer-1000 (7 networks) segmentation in MNI space."""
    fname = (f"sub-0{subject}_space-MNI152NLin2009cAsym_atlas-Schaefer18_"
             f"parcel-1000Par7Net_desc-dseg_parcellation.nii.gz")
    return os.path.join(data_dir, "fmri", f"sub-0{subject}", "atlas", fname)


def load_fmri(data_dir: str, subject: int) -> dict:
    """Load parcel time series for Friends (s1-s6) and Movie10.

    Keys are run names such as ``s01e01a`` or ``bourne01``. The two repeats of
    *Hidden Figures* and *Life* are averaged (as in the Algonauts tutorial).
    """
    fmri = {}
    for task in ("friends", "movie10"):
        with h5py.File(fmri_path(data_dir, subject, task), "r") as f:
            for key, val in f.items():
                fmri[str(key[13:])] = val[:].astype(np.float32)
    for movie, n_splits in (("figures", 12), ("life", 5)):
        for s in range(n_splits):
            name = movie + format(s + 1, "02")
            reps = [k for k in list(fmri.keys()) if name in k]
            fmri[name] = ((fmri[reps[0]] + fmri[reps[1]]) / 2).astype(np.float32)
            del fmri[reps[0]]
            del fmri[reps[1]]
    return fmri


def load_stimulus_features(data_dir: str, modality: str = "all") -> dict:
    """Load the PCA-reduced (250 PCs) features distributed with the Algonauts tutorial.

    ``modality`` is a modality code from :data:`MODALITY_FEATURES` or a single
    feature family name (``visual``/``audio``/``language``).
    """
    families = [modality] if modality in FEATURE_KEYS else MODALITY_FEATURES[modality]
    features = {}
    for fam in families:
        path = os.path.join(data_dir, "stimulus_features", "pca", "friends_movie10", fam,
                            "features_train.npy")
        features[fam] = np.load(path, allow_pickle=True).item()
    return features


def _movie_splits(fmri: dict, movie: str) -> list:
    movie_id = movie[8:]  # 'friends-s01' -> 's01', 'movie10-bourne' -> 'bourne'
    return [key for key in fmri if movie_id in key[:len(movie_id)]]


def align_features_and_fmri_samples(features: dict, fmri: dict, hrf_delay: int, movies: list,
                                    excluded_samples_start: int = EXCLUDED_SAMPLES_START,
                                    excluded_samples_end: int = EXCLUDED_SAMPLES_END,
                                    stimulus_window: int = STIMULUS_WINDOW):
    """Build the (samples x features) design matrix and (samples x parcels) targets.

    Vectorised re-implementation of the Algonauts tutorial function with the
    exact same indexing rules: visual/audio use a window of ``stimulus_window``
    chunks ending ``hrf_delay`` TRs before the fMRI sample, language uses the
    single chunk ``hrf_delay`` TRs before it.
    """
    xs, ys = [], []
    start, end, sw = excluded_samples_start, excluded_samples_end, stimulus_window
    for movie in movies:
        for split in _movie_splits(fmri, movie):
            y = fmri[split][start:-end]
            n = len(y)
            s = np.arange(n)
            blocks = []
            for mod, feats in features.items():
                F = feats[split]
                if mod in ("visual", "audio"):
                    idx_start = np.where(s < sw + hrf_delay, start, s + start - hrf_delay - sw + 1)
                    idx_end = idx_start + sw
                    over = idx_end > len(F)
                    idx_start = np.where(over, len(F) - sw, idx_start)
                    rows = idx_start[:, None] + np.arange(sw)[None, :]
                    blocks.append(F[rows].reshape(n, -1))
                elif mod == "language":
                    idx = np.where(s < hrf_delay, start, s + start - hrf_delay)
                    last = idx >= len(F) - hrf_delay
                    idx = np.where(last, len(F) - 1, idx)
                    blocks.append(F[idx])
                else:
                    raise ValueError(f"unknown feature family {mod}")
            xs.append(np.concatenate(blocks, axis=1).astype(np.float32))
            ys.append(y.astype(np.float32))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def load_train_test(data_dir: str, subject: int, modality: str, hrf_delay: int,
                    movies_train: list, movies_test: list, fmri: dict | None = None):
    """Convenience wrapper returning ``X_train, y_train, X_test, y_test``."""
    if fmri is None:
        fmri = load_fmri(data_dir, subject)
    features = load_stimulus_features(data_dir, modality)
    X_tr, y_tr = align_features_and_fmri_samples(features, fmri, hrf_delay, movies_train)
    X_te, y_te = align_features_and_fmri_samples(features, fmri, hrf_delay, movies_test)
    return X_tr, y_tr, X_te, y_te
