"""Shared configuration and command-line options for the replication scripts.

Two analysis *variants* are supported:

``code`` (default)
    Reproduces the numbers reported in the paper. These are the settings that
    were actually used to produce the published figures:
    HRF delay = 2 TRs, FC computed on all available sessions (Friends s1-s6 +
    Movie10), ablations on the official Algonauts 2025 baseline Ridge models,
    BandRidge readout bands = consecutive chunks of 50 parcels.

``paper``
    Follows the Methods text literally: HRF delay = 3 TRs, FC computed on the
    training split only (Friends s1-s5 + Movie10), a RidgeCV model trained by
    us on the training split only (no test-season leakage), BandRidge readout
    bands = the 17 Schaefer networks.

Every individual setting can also be overridden on the command line.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, asdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SUBJECTS = [1, 2, 3, 5]
MAIN_SUBJECT = 1  # subject shown in the paper figures

MOVIES_TRAIN = [
    "friends-s01", "friends-s02", "friends-s03", "friends-s04", "friends-s05",
    "movie10-bourne", "movie10-figures", "movie10-life", "movie10-wolf",
]
MOVIES_TEST = ["friends-s06"]
TEST_KEY_PREFIX = "s06"  # fMRI dict keys of the held-out season

EXCLUDED_SAMPLES_START = 5
EXCLUDED_SAMPLES_END = 5
STIMULUS_WINDOW = 5
N_PARCELS = 1000

MODALITIES = ["a", "v", "l", "av", "al", "vl", "all"]
K_CORE = 250  # size of the FC core S_FC (broken-stick elbow ~240, rounded to the 50-step grid)

VARIANTS = {
    "code": dict(hrf_delay=2, fc_split="all", ridge="official", bands="chunks50"),
    "paper": dict(hrf_delay=3, fc_split="train", ridge="clean", bands="networks17"),
}


@dataclass
class Config:
    variant: str
    data_dir: str
    results_dir: str
    hrf_delay: int
    fc_split: str
    ridge: str
    bands: str
    subjects: list
    device: str
    seed: int
    force: bool

    def out(self, *parts: str) -> str:
        """Path inside the results directory (parent dirs are created)."""
        path = os.path.join(self.results_dir, *parts)
        os.makedirs(os.path.dirname(path) if os.path.splitext(path)[1] else path, exist_ok=True)
        return path

    def as_dict(self) -> dict:
        return asdict(self)


def build_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--variant", choices=sorted(VARIANTS), default="code",
                   help="'code' reproduces the published numbers, 'paper' follows the Methods text")
    p.add_argument("--data-dir", default=os.path.join(PROJECT_ROOT, "data"),
                   help="Root of the Algonauts 2025 data (see README)")
    p.add_argument("--results-dir", default=None,
                   help="Output directory (default: results/<variant>)")
    p.add_argument("--hrf-delay", type=int, default=None, help="Override HRF delay in TRs")
    p.add_argument("--fc-split", choices=["all", "train"], default=None,
                   help="Override which sessions are used to compute FC")
    p.add_argument("--ridge", choices=["official", "clean"], default=None,
                   help="Override the baseline Ridge used for ablations")
    p.add_argument("--bands", choices=["chunks50", "networks17"], default=None,
                   help="Override BandRidge readout bands")
    p.add_argument("--subjects", type=str, default=",".join(map(str, SUBJECTS)),
                   help="Comma-separated subject ids")
    p.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for model training")
    p.add_argument("--force", action="store_true", help="Recompute even if cached outputs exist")
    return p


def resolve(args: argparse.Namespace) -> Config:
    base = dict(VARIANTS[args.variant])
    for key in ("hrf_delay", "fc_split", "ridge", "bands"):
        val = getattr(args, key)
        if val is not None:
            base[key] = val
    results_dir = args.results_dir or os.path.join(PROJECT_ROOT, "results", args.variant)
    os.makedirs(results_dir, exist_ok=True)
    device = args.device
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config(
        variant=args.variant,
        data_dir=os.path.abspath(args.data_dir),
        results_dir=os.path.abspath(results_dir),
        subjects=[int(s) for s in str(args.subjects).split(",") if s.strip()],
        device=device,
        seed=args.seed,
        force=args.force,
        **base,
    )
    print(f"[config] variant={cfg.variant} hrf_delay={cfg.hrf_delay} fc_split={cfg.fc_split} "
          f"ridge={cfg.ridge} bands={cfg.bands} subjects={cfg.subjects} device={cfg.device}")
    print(f"[config] data={cfg.data_dir}\n[config] results={cfg.results_dir}")
    return cfg


def save_json(path: str, obj) -> None:
    import json

    import numpy as np

    def default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=default)
    print(f"[saved] {path}")
