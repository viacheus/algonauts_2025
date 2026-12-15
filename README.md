# Functional Connectivity Localizes a Distributed Supramodal Core for Naturalistic Viewing — replication code

Code to reproduce every figure and table of

> Fokin V., Sherafati A. (2025). *Functional Connectivity Localizes a Distributed Supramodal Core for
> Naturalistic Viewing.* bioRxiv. doi:[10.1101/2025.11.01.685026](https://doi.org/10.1101/2025.11.01.685026)

The analysis uses the [Algonauts 2025 Challenge](https://algonautsproject.com/) data (CNeuroMod
*Friends* seasons 1–6 and *Movie10*, Schaefer-1000 parcellation, subjects 1, 2, 3, 5).

**Pipeline in one paragraph.** For every parcel we compute its absolute-FC *strength*
(`Σ_j≠i |FC_ij|`), rank parcels by it and ablate them (top/bottom × keep/drop) while measuring the
encoding accuracy of a multimodal Ridge model on the held-out season 6 (Fig. 4). A broken-stick fit of
the resulting `R(k)` curves places the elbow at k ≈ 250 → the FC core **S_FC** (Fig. 5). Retraining a
banded-ridge encoder on S_FC improves accuracy. Seven modality-specific encoders (a, v, l, av, al, vl,
all) each define a core **S_mod** with the same broken-stick rule; all S_mod are enriched in S_FC
(Fig. 6A); their intersection is the supramodal core **S_sup** (Fig. 6B), which partially overlaps the
classical pSTS audiovisual ROI (Fig. 7, Table 2) and is labelled anatomically in the Supplement.

---

## 1. Installation

Python 3.10–3.12. CPU is sufficient; a CUDA GPU makes the BandRidge trainings ~10× faster.

```bash
git clone https://github.com/viacheus/algonauts_2025.git
cd algonauts_2025
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # exact versions used for verification
pip install -e .                  # optional; scripts also run without it
```

Surface plots use `fsaverage5` (bundled with nilearn). Step 10 downloads the Harvard-Oxford and
Destrieux atlases to `~/nilearn_data` on first use.

## 2. Data

Obtain the Algonauts 2025 data (fMRI: `algonauts_2025.competitors` dataset; stimulus features and
baseline models: the *tutorial data*, requested through the form linked from the official Algonauts
2025 tutorial notebook) and arrange it as follows (default location `./data`, or pass `--data-dir`):

```
data/
├── fmri/
│   └── sub-0{1,2,3,5}/
│       ├── func/sub-0X_task-friends_space-MNI152NLin2009cAsym_atlas-Schaefer18_parcel-1000Par7Net_desc-s123456_bold.h5
│       ├── func/sub-0X_task-movie10_space-MNI152NLin2009cAsym_atlas-Schaefer18_parcel-1000Par7Net_bold.h5
│       └── atlas/sub-0X_space-MNI152NLin2009cAsym_atlas-Schaefer18_parcel-1000Par7Net_desc-dseg_parcellation.nii.gz
├── stimulus_features/pca/friends_movie10/
│   ├── visual/features_train.npy      # slow_r50 blocks.5.pool, PCA
│   ├── audio/features_train.npy       # MFCC, PCA
│   └── language/features_train.npy    # bert-base-uncased, PCA
└── trained_encoding_models/           # only needed for --ridge official (default)
    └── trained_encoding_model_sub-0X_modality-all.npy
```

No feature extraction is needed: the paper uses the PCA features distributed with the tutorial.
The Schaefer 17-network order file is shipped in `atlas/`.

## 3. Running

```bash
bash scripts/run_all.sh                    # everything, published settings
bash scripts/run_all.sh --variant paper    # everything, settings as written in Methods
python scripts/04_broken_stick.py --help   # every step has the same common options
```

Outputs go to `results/<variant>/`; paper figures are collected in `results/<variant>/figures/`.
Each step caches its outputs (model checkpoints, per-parcel scores); use `--force` to recompute.

| Step | Script | Paper result | Main outputs |
|---|---|---|---|
| 1 | `01_fc_strength.py` | FC & strength (Methods), **Fig. 3A** | `fc/sub-XX/strength_*.npy`, `figures/fig3A_fc_matrix_sub-01.png` |
| 2 | `02_ridge_predictions.py` | baseline Ridge accuracy on s06 | `ridge/sub-XX/r.npy` |
| 3 | `03_ablation.py` | **Fig. 4** (ablation + null), **Fig. 1** (FC thresholds p80/p90/p95) | `figures/fig4_*.png`, `figures/fig1_*.png` |
| 4 | `04_broken_stick.py` | **Fig. 5C–F**, k* and **S_FC** | `figures/fig5CF_*.png`, `broken_stick/summary.json`, `cores/s_fc_indices.npy` |
| 5 | `05_core_maps.py` | **Fig. 5A**, **Fig. 5B** | `figures/fig5A_*.png`, `figures/fig5B_*.png` |
| 6 | `06_retrain_core.py` | "Retraining on Core Parcels" (ΔR) | `retrain_core/summary.json` |
| 7 | `07_modality_models.py` | 7 modality encoders | `bandridge/sub-01/hrfH/<m>/all_parcels/` |
| 8 | `08_modality_cores.py` | **Fig. 6A** (fraction, fold, p), **Fig. 6B**, S_mod, S_sup | `figures/fig6*.png`, `modality_cores/enrichment.json`, `cores/*.npy` |
| 9 | `09_psts_overlap.py` | **Fig. 7**, **Table 2** | `figures/fig7_*.png`, `psts/table2.{json,csv}` |
| 10 | `10_atlas_tables.py` | **Supplementary tables** (Harvard-Oxford, Destrieux) | `atlas_tables/*.csv` |
| 11 | `11_hrf_sweep.py` | **Table 1** (HRF delay 1–5) | `hrf_sweep/table1_sub-01.csv` |
| 12 | `12_median_mask.py` | **Fig. 3B** (prior work: all vs above-median-FC parcels) | `figures/fig3B_median_mask.png` |

Approximate CPU run time (Apple M-series, 16 GB RAM): steps 1–5 ≈ 15 min (+ ≈ 4 min/subject for
`--ridge clean`); every BandRidge model ≈ 10 min (14 models in total: steps 6, 7, 11, 12); steps 8–10 a
few minutes. Everything ran on a 16 GB machine.

### Analysis variants

The published numbers were produced with settings that differ in a few places from the Methods text.
`--variant code` (default) reproduces the published numbers; `--variant paper` follows the text.
Each setting can also be changed individually.

| Setting | `--variant code` (published) | `--variant paper` (Methods text) | Flag |
|---|---|---|---|
| HRF delay | 2 TRs | 3 TRs | `--hrf-delay` |
| Sessions used for FC | all (Friends s1–s6 + Movie10) | training split only (s1–s5 + Movie10) | `--fc-split {all,train}` |
| Ridge for ablations (Figs. 1, 4, 5) | official Algonauts baseline (fit on s1–s6 + Movie10) | RidgeCV fit here on s1–s5 + Movie10 | `--ridge {official,clean}` |
| BandRidge readout bands | blocks of 50 consecutive parcels | the 17 Schaefer networks | `--bands {chunks50,networks17}` |

## 4. Verification

The pipeline was checked against the intermediate results of the original (private) analysis on the
same data:

| Quantity | Result |
|---|---|
| Feature/fMRI alignment | byte-identical to the Algonauts tutorial function |
| FC strengths (Pearson, Spearman; sub-01/02/05) | identical |
| Broken-stick on the saved R(k) curves | k* = 250 (top-keep), 740 (bottom-drop) — as in Fig. 5 |
| Broken-stick with `--ridge clean`, sub-01 | k* = 250 / 770 / 230 / 740 — identical to Fig. 5C–F, i.e. the elbow does not depend on the test-season leak |
| Retraining (original checkpoints) | all→S_FC 0.2648, S_FC model 0.2950, top-100 model 0.3437 |
| S_mod for all 7 models (original checkpoints) | identical sets; fold enrichment 2.21/2.06/2.33/1.94/2.33/2.13/2.14 (Fig. 6A) |
| S_sup / S_sup ∩ S_FC | 152 / 126 parcels |
| Table 2 | overlap 5, Jaccard 0.0382, precision 0.0397, recall 0.50, Fisher p = hypergeometric p = 4.38e-3 |
| Supplementary atlas tables | identical (all 152 parcels, both atlases) |

BandRidge training is stochastic (initialisation, shuffling; the original runs were not seeded). With
`--seed` the new runs are reproducible, but retrained models differ slightly from the published
checkpoints, so numbers from steps 6–8, 11 and 12 can move by a few thousandths of r.

## 5. Known discrepancies between the paper and the original code

1. **HRF delay.** Table 1 selects 3 TRs, but all published analyses used `hrf_delay = 2`.
2. **FC estimation set.** Methods: FC "computed on training data". Code: all runs including season 6.
3. **Ridge used for ablations.** The official Algonauts baseline models were fit on Friends s1–s6, so
   season 6 is not held out for Figs. 1, 4, 5. `--ridge clean` removes the leak; the k* values for
   sub-01 are unchanged (see above).
4. **Bands.** Methods: 17 Schaefer networks. Code: blocks of 50 parcels.
5. **Early stopping.** BandRidge used season 6 as the validation set for early stopping and the LR
   schedule (kept as is).
6. **Broken-stick.** The two segments are fitted independently and share the breakpoint sample (no
   continuity constraint). The k-grid is 10 for the FC ablation curves and 50 for the modality curves.
7. **ΔR = 0.049 (~16.5%).** The comparison described in the text (S_FC-trained model vs. all-parcel
   model, both on S_FC) gives **ΔR = 0.030 (+11.4%)**. The published 0.049 / 16.5% equals the
   difference between the top-100 and the top-250 retrained models (0.3437 − 0.2950). Step 6 reports
   both.
8. **Strength type.** Fig. 4 uses Spearman-FC strength; Fig. 5 and the core S_FC use Pearson-FC
   strength. Step 3 produces both.
9. **Significance in Fig. 6A.** Hypergeometric p-values; step 8 also reports Benjamini–Hochberg q
   (all < 1e-40).
10. **Re-implemented items.** The original scripts for Fig. 1, Table 1, Fig. 3B and the Supplementary
    tables are not part of the archive. Steps 3, 11, 12 and 10 re-implement them. Step 10 reproduces
    the published tables exactly (Harvard-Oxford cort/sub maxprob-thr25-2mm, Destrieux 2009
    lateralized, centroid lookup). Fig. 3B comes from the earlier CCN 2025 abstract. Step 12 re-runs
    that comparison with the current encoder and gives +14% instead of the reported +45.4%.
11. **Permutation p in Table 2** is Monte-Carlo (10,000 draws): ≈ 4.4–4.8e-3 depending on the seed.

## 6. Repository layout

```
algonauts_2025/      library: data loading/alignment, FC, Ridge/BandRidge, ablation, broken-stick, plots
scripts/             numbered pipeline steps + run_all.sh
atlas/               Schaefer-1000 17-network order file
```

## Citation

```bibtex
@article{fokin2025supramodal,
  title   = {Functional Connectivity Localizes a Distributed Supramodal Core for Naturalistic Viewing},
  author  = {Fokin, Viacheslav and Sherafati, Arefeh},
  journal = {bioRxiv},
  year    = {2025},
  doi     = {10.1101/2025.11.01.685026}
}
```
