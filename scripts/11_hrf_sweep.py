"""Step 11 — HRF-delay selection (Table 1).

Trains the all-modality BandRidge model on all parcels for HRF delays of 1-5 TRs and
reports the mean held-out r. The original sweep script is not part of the archive; this is a
re-implementation with the same encoder, so absolute values can differ slightly from Table 1.

Outputs: hrf_sweep/table1.csv
"""
import _bootstrap  # noqa: F401

from algonauts_2025.config import MAIN_SUBJECT, build_parser, resolve
from algonauts_2025.encoding import run_bandridge

DELAYS = [1, 2, 3, 4, 5]


def main():
    p = build_parser(__doc__)
    p.set_defaults(subjects=str(MAIN_SUBJECT))
    cfg = resolve(p.parse_args())
    for s in cfg.subjects:
        rows = [(h, float(run_bandridge(cfg, s, "all", hrf_delay=h)["r_test"].mean())) for h in DELAYS]
        path = cfg.out("hrf_sweep", f"table1_sub-{s:02d}.csv")
        with open(path, "w") as f:
            f.write("hrf_delay,mean_r\n" + "".join(f"{h},{r:.6f}\n" for h, r in rows))
        print(f"sub-{s:02d}\n" + "\n".join(f"  HRF {h}: mean R = {r:.6f}" for h, r in rows))


if __name__ == "__main__":
    main()
