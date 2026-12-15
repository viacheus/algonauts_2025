"""Schaefer-1000 atlas helpers: 17-network membership and parcel centroids."""
from __future__ import annotations

import os
import re
from collections import defaultdict

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine

ORDER_FILE_17 = "Schaefer2018_1000Parcels_17Networks_order.txt"


def network_groups(data_dir: str) -> dict:
    """Map each of the 17 Schaefer networks to its (0-based) parcel indices.

    Reads ``<data_dir>/fmri/Schaefer2018_1000Parcels_17Networks_order.txt``
    (shipped in this repository under ``atlas/`` and copied/linked by the user).
    """
    path = os.path.join(data_dir, "fmri", ORDER_FILE_17)
    if not os.path.exists(path):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "atlas", ORDER_FILE_17)
    groups = defaultdict(list)
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            m = re.search(r"17Networks_[LR]H_([^_]+)", parts[1])
            if m:
                groups[m.group(1)].append(int(parts[0]) - 1)
    return dict(groups)


def parcel_network_labels(data_dir: str, n_parcels: int = 1000) -> np.ndarray:
    labels = np.empty(n_parcels, dtype=object)
    for net, idx in network_groups(data_dir).items():
        labels[idx] = net
    return labels


def parcel_centroids(atlas_path: str, n_parcels: int = 1000) -> np.ndarray:
    """(P, 3) MNI centroid of every parcel (mean coordinate of its voxels)."""
    img = nib.load(atlas_path)
    data = img.get_fdata().astype(int)
    cents = np.full((n_parcels, 3), np.nan)
    for label in range(1, n_parcels + 1):
        vox = np.column_stack(np.where(data == label))
        if vox.size:
            cents[label - 1] = apply_affine(img.affine, vox).mean(axis=0)
    return cents
