"""Step 7 — Matched BandRidge encoders per modality: a, v, l, av, al, vl, all.

Stores per-parcel r on the training and the held-out season for every model
(the 'all' model is shared with step 6). Default subject: sub-01, as in the paper.
"""
import _bootstrap  # noqa: F401

from algonauts_2025.config import MAIN_SUBJECT, MODALITIES, build_parser, resolve
from algonauts_2025.encoding import run_bandridge


def main():
    p = build_parser(__doc__)
    p.set_defaults(subjects=str(MAIN_SUBJECT))
    cfg = resolve(p.parse_args())
    for s in cfg.subjects:
        for m in MODALITIES:
            r = run_bandridge(cfg, s, m, predict_train=True)
            print(f"sub-{s:02d} {m:>3}: mean r(test)={r['r_test'].mean():.4f} mean r(train)={r['r_train'].mean():.4f}")


if __name__ == "__main__":
    main()
