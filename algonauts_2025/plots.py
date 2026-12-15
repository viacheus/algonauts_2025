"""Cortical-surface renderings of parcel sets (fsaverage5, four standard views)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from nilearn import datasets, plotting, surface  # noqa: E402

VIEWS = [("left", "lateral", "Left Lateral"), ("right", "lateral", "Right Lateral"),
         ("left", "medial", "Left Medial"), ("right", "medial", "Right Medial")]

_FSAVG = None


def _fsaverage():
    global _FSAVG
    if _FSAVG is None:
        _FSAVG = datasets.fetch_surf_fsaverage("fsaverage5")
    return _FSAVG


def parcel_volume(values: np.ndarray, atlas_path: str) -> nib.Nifti1Image:
    """Paint per-parcel values (length P, parcel i -> label i+1) into the atlas volume."""
    img = nib.load(atlas_path)
    lab = img.get_fdata().astype(int)
    lut = np.concatenate([[0.0], np.asarray(values, float)])
    vol = np.where((lab > 0) & (lab < len(lut)), lut[np.clip(lab, 0, len(lut) - 1)], 0.0)
    return nib.Nifti1Image(vol, img.affine)


def _textures(vol_img, interpolation="linear"):
    fs = _fsaverage()
    return {"left": surface.vol_to_surf(vol_img, fs.pial_left, interpolation=interpolation),
            "right": surface.vol_to_surf(vol_img, fs.pial_right, interpolation=interpolation)}


def _figure(side_width=0.35):
    fig = plt.figure(figsize=(12, 7))
    gs = plt.GridSpec(2, 3, width_ratios=[1, 1, side_width], left=0.03, right=0.97, bottom=0.04,
                      top=0.9, wspace=0.02, hspace=0.02)
    axes = [fig.add_subplot(gs[i // 2, i % 2], projection="3d") for i in range(4)]
    return fig, gs, axes


def plot_parcel_values(values, atlas_path, out_path, title, cmap="coolwarm", vmin=0.0, vmax=1.0,
                       threshold=0.5, interpolation="nearest"):
    """Continuous / binary parcel map with a colour bar (Fig. 5A style)."""
    fs = _fsaverage()
    tex = _textures(parcel_volume(values, atlas_path), interpolation)
    fig, gs, axes = _figure()
    for ax, (hemi, view, ttl) in zip(axes, VIEWS):
        plotting.plot_surf_stat_map(getattr(fs, f"infl_{hemi}"), tex[hemi], hemi=hemi, view=view,
                                    colorbar=False, cmap=cmap, threshold=threshold,
                                    bg_map=getattr(fs, f"sulc_{hemi}"), axes=ax, vmin=vmin, vmax=vmax,
                                    title=ttl)
    cax = fig.add_subplot(gs[0, 2])
    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap(cmap), norm=plt.Normalize(vmin=vmin, vmax=vmax))
    fig.colorbar(sm, cax=cax)
    fig.suptitle(title, fontsize=15)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_parcel_layers(layers, atlas_path, out_path, title, n_parcels=1000, threshold=0.5,
                       note: str | None = None):
    """Categorical overlay of parcel sets. ``layers`` = [(indices, rgba_or_hex, label), ...];
    later layers are drawn on top of earlier ones (Figs. 6B and 7)."""
    fs = _fsaverage()
    hemi_tex = {"left": None, "right": None}
    for code, (idx, _, _) in enumerate(layers, start=1):
        vec = np.zeros(n_parcels)
        vec[np.asarray(idx, dtype=int)] = 1.0
        tex = _textures(parcel_volume(vec, atlas_path))
        for hemi in hemi_tex:
            if hemi_tex[hemi] is None:
                hemi_tex[hemi] = np.zeros_like(tex[hemi])
            hemi_tex[hemi][tex[hemi] > threshold] = code
    cmap = ListedColormap([(0, 0, 0, 0)] + [c for _, c, _ in layers])
    fig, gs, axes = _figure()
    for ax, (hemi, view, ttl) in zip(axes, VIEWS):
        plotting.plot_surf_stat_map(getattr(fs, f"infl_{hemi}"), hemi_tex[hemi], hemi=hemi, view=view,
                                    colorbar=False, cmap=cmap, bg_map=getattr(fs, f"sulc_{hemi}"),
                                    bg_on_data=False, axes=ax, vmin=0.0, vmax=float(len(layers)),
                                    threshold=0.5, title=ttl)
    ax_leg = fig.add_subplot(gs[:, 2])
    ax_leg.axis("off")
    ax_leg.legend(handles=[mpatches.Patch(color=c, label=f"{lab} (n={len(idx)})") for idx, c, lab in layers],
                  loc="center", frameon=False)
    if note:
        ax_leg.text(0.0, 0.15, note, fontsize=9, va="top")
    fig.suptitle(title, fontsize=15)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
