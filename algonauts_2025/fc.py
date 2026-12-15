"""Functional connectivity (FC) and absolute-FC parcel strength."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from .config import TEST_KEY_PREFIX


def fmri_timeseries(fmri: dict, split: str = "all") -> np.ndarray:
    """Concatenate all runs into a (T, P) array.

    ``split='all'`` uses every available run (Friends s1-s6 + Movie10), as in the
    original analysis; ``split='train'`` drops the held-out season (s06).
    """
    keys = list(fmri.keys())
    if split == "train":
        keys = [k for k in keys if not k.startswith(TEST_KEY_PREFIX)]
    elif split != "all":
        raise ValueError("split must be 'all' or 'train'")
    return np.concatenate([fmri[k] for k in keys], axis=0)


def fc_matrix(timeseries: np.ndarray, method: str = "pearson") -> np.ndarray:
    """Parcel x parcel correlation matrix from a (T, P) time series."""
    if method == "pearson":
        return np.corrcoef(timeseries.T)
    if method == "spearman":
        ranks = np.apply_along_axis(rankdata, 0, timeseries)
        return np.corrcoef(ranks.T)
    raise ValueError("method must be 'pearson' or 'spearman'")


def node_strength(fc: np.ndarray, percentile: float | None = None) -> np.ndarray:
    """strength_i = sum_{j != i} |FC_ij|.

    If ``percentile`` is given (e.g. 80), absolute off-diagonal FC values below
    that percentile are zeroed before summing (robustness check, Fig. 1).
    """
    corr = fc.copy().astype(np.float32)
    np.fill_diagonal(corr, 0.0)
    abs_corr = np.abs(corr)
    if percentile is not None:
        off = abs_corr[~np.eye(abs_corr.shape[0], dtype=bool)]
        thr = np.percentile(off, percentile)
        abs_corr = np.where(abs_corr >= thr, abs_corr, 0.0).astype(np.float32)
    return np.sum(abs_corr, axis=1)
