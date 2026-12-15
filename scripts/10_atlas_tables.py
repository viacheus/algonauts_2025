"""Step 10 — Supplementary tables: anatomical labels of the supramodal core S_sup
(intersection of the seven S_mod) in the Harvard-Oxford and Destrieux atlases.

Each parcel is represented by its centroid (sub-01 segmentation, MNI) and labelled by the
atlas voxel containing it: Harvard-Oxford cortical / subcortical maxprob-thr25-2mm and
Destrieux 2009 (lateralized). Unlabelled centroids are reported as 'Background'.
Atlases are downloaded by nilearn on first use (~/nilearn_data).

Outputs (results/<variant>/atlas_tables/): s_sup_parcels_detailed.csv,
  counts_harvard_oxford_cortical.csv, counts_harvard_oxford_subcortical.csv, counts_destrieux.csv
"""
import _bootstrap  # noqa: F401

import os

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.affines import apply_affine
from nilearn import datasets

from algonauts_2025.atlas import parcel_centroids
from algonauts_2025.config import MAIN_SUBJECT, N_PARCELS, build_parser, resolve
from algonauts_2025.data import atlas_nifti_path


def lookup(maps, names, xyz):
    img = nib.load(maps) if isinstance(maps, str) else maps
    data = np.asarray(img.get_fdata()).astype(int)
    ijk = np.rint(apply_affine(np.linalg.inv(img.affine), xyz)).astype(int)
    out = []
    for v in ijk:
        inside = all(0 <= a < s for a, s in zip(v, data.shape))
        out.append(names(data[tuple(v)]) if inside else "Background")
    return out


def main():
    cfg = resolve(build_parser(__doc__).parse_args())
    s_sup = np.load(os.path.join(cfg.results_dir, "cores", "s_sup_indices.npy"))
    xyz = parcel_centroids(atlas_nifti_path(cfg.data_dir, MAIN_SUBJECT), N_PARCELS)[s_sup]

    ho_c = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
    ho_s = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm")
    des = datasets.fetch_atlas_destrieux_2009(lateralized=True)
    if hasattr(des.labels, "columns"):  # nilearn >= 0.11: DataFrame indexed by label value
        des_map = dict(zip(des.labels.index, des.labels["name"]))
    else:  # older nilearn: records (index, name)
        des_map = {int(i): (n.decode() if isinstance(n, bytes) else n) for i, n in des.labels}

    df = pd.DataFrame({
        "parcel_index": s_sup, "x": xyz[:, 0].round(3), "y": xyz[:, 1].round(3), "z": xyz[:, 2].round(3),
        "harvard_oxford_cortical": lookup(ho_c.maps, lambda v: ho_c.labels[v].replace(", ", "; "), xyz),
        "harvard_oxford_subcortical": lookup(ho_s.maps, lambda v: ho_s.labels[v], xyz),
        "destrieux": lookup(des.maps, lambda v: des_map.get(v, "Background"), xyz),
    })
    df = df.replace({"Unknown": "Background"})
    out_dir = cfg.out("atlas_tables")
    df.to_csv(os.path.join(out_dir, "s_sup_parcels_detailed.csv"), index=False)
    for col, name in [("harvard_oxford_cortical", "counts_harvard_oxford_cortical.csv"),
                      ("harvard_oxford_subcortical", "counts_harvard_oxford_subcortical.csv"),
                      ("destrieux", "counts_destrieux.csv")]:
        counts = df[col].value_counts().rename_axis("area").reset_index(name="count")
        counts.to_csv(os.path.join(out_dir, name), index=False)
        print(f"\n{col} (|S_sup|={len(df)}):\n{counts.head(10).to_string(index=False)}")


if __name__ == "__main__":
    main()
