"""Smoothing + piecewise ("broken-stick") breakpoint of an ablation curve R(k)."""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import savgol_filter
from sklearn.isotonic import IsotonicRegression

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def smooth_curve(k: np.ndarray, r: np.ndarray, isotonic: bool = False,
                 sg_window: int = 11, sg_poly: int = 2, post_window: int = 7):
    """Savitzky–Golay smoothing for keep/top-drop curves; isotonic (increasing)
    regression followed by a gentle SG(7, 2) pass for the bottom-drop curve."""
    finite = np.isfinite(r) & np.isfinite(k)
    k, r = k[finite], r[finite]
    n = len(r)
    if isotonic:
        s = IsotonicRegression(increasing=True, out_of_bounds="clip").fit_transform(
            k.astype(np.float64), r.astype(np.float64))
        w = max(3, min(n if n % 2 else n - 1, post_window if post_window % 2 else post_window - 1))
        s = savgol_filter(s, window_length=w, polyorder=min(sg_poly, w - 1), mode="interp")
    else:
        w = max(3, min(n if n % 2 else n - 1, sg_window if sg_window % 2 else sg_window - 1))
        s = savgol_filter(r, window_length=w, polyorder=min(sg_poly, w - 1), mode="interp")
    return k, s


def broken_stick(k: np.ndarray, y: np.ndarray) -> dict:
    """Grid search over breakpoints; two OLS lines fitted to k[:i+1] and k[i:]
    (sharing the breakpoint sample); the breakpoint minimising total SSE wins."""
    n = len(y)
    best = None
    for i in range(2, n - 2):
        k1, y1, k2, y2 = k[:i + 1], y[:i + 1], k[i:], y[i:]
        m1, b1 = np.polyfit(k1, y1, 1)
        m2, b2 = np.polyfit(k2, y2, 1)
        sse = np.sum((y1 - (m1 * k1 + b1)) ** 2) + np.sum((y2 - (m2 * k2 + b2)) ** 2)
        if best is None or sse < best["sse"]:
            best = dict(sse=float(sse), split_index=i, k_star=float(k[i]), r_at_k_star=float(y[i]),
                        m1=float(m1), b1=float(b1), m2=float(m2), b2=float(b2))
    angle = abs(math.degrees(math.atan(best["m2"])) - math.degrees(math.atan(best["m1"])))
    best["angle_deg"] = float(min(angle, 180 - angle))
    return best


def analyse_curve(k, r, isotonic: bool = False) -> dict:
    ks, s = smooth_curve(np.asarray(k, float), np.asarray(r, float), isotonic=isotonic)
    fit = broken_stick(ks, s)
    fit.update(k=ks.tolist(), r_smooth=s.tolist(), smoothing="isotonic+savgol" if isotonic else "savgol")
    return fit


def draw_fit(ax, fit: dict, title: str):
    k, s = np.asarray(fit["k"]), np.asarray(fit["r_smooth"])
    ks = fit["k_star"]
    ax.plot(k, s, color="tab:blue", label="R_smooth(k)")
    ax.axvline(ks, color="tab:green", ls="--", label=f"k*={ks:.0f}")
    left, right = k[k <= ks], k[k >= ks]
    ax.plot(left, fit["m1"] * left + fit["b1"], color="tab:orange", label="segment 1")
    ax.plot(right, fit["m2"] * right + fit["b2"], color="tab:red", label="segment 2")
    ax.set_title(title)
    ax.set_xlabel("k (mask size)")
    ax.set_ylabel("R_smooth")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8)


def plot_fit_grid(fits: list, out_path: str, ncols: int = 4):
    """fits: list of (title, fit dict)."""
    nrows = int(np.ceil(len(fits) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.8 * nrows), squeeze=False)
    for ax in axes.ravel()[len(fits):]:
        ax.axis("off")
    for ax, (title, fit) in zip(axes.ravel(), fits):
        draw_fit(ax, fit, title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
