"""Encoding-accuracy metrics."""
import numpy as np
from sklearn.metrics import r2_score


def parcelwise_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Pearson r per parcel for (T, P) arrays; constant / non-finite cases map to 0."""
    assert y_true.shape == y_pred.shape
    r = np.zeros(y_true.shape[1], dtype=np.float32)
    for p in range(y_true.shape[1]):
        a, b = y_true[:, p], y_pred[:, p]
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            continue
        val = np.corrcoef(a, b)[0, 1]
        r[p] = float(val) if np.isfinite(val) else 0.0
    return r


def parcelwise_r2(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return r2_score(y_true, y_pred, multioutput="raw_values")
