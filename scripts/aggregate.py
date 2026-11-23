"""Combine the member predictions of predict.py into the HMC-WM ensemble prediction of each split.

The point prediction is the member average of the outputs that determine the decision outcomes. The predictive
distribution pools the draws of all members and widens them by a Gaussian whose SD per outcome is the SD of the
validation residuals of the ensemble mean (conformal widening). The result <out>/<split>.npz holds the point outputs,
the feedback-off outputs, the ensemble draw mean and the predictive quantiles at seven levels.

  python scripts/aggregate.py --data HMC-Bench --members predictions --out HMC-Bench/predictions/hmcwm \
      --splits validation test_iid test_parameter_ood test_mechanism_ood test_sensor_ood
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmcwm.data import load_split                                                 # noqa: E402
from hmcwm.evaluation import QUANTILE_LEVELS, conformal_residuals, widen         # noqa: E402
from hmcwm.targets import outcome_matrix                                          # noqa: E402


def member_files(directory):
    files = sorted(Path(directory).glob("*.npz"))
    if not files:
        raise SystemExit(f"no member predictions in {directory}")
    return files


def combine(directory):
    sums, draws, ids = {}, [], None
    files = member_files(directory)
    for path in files:
        with np.load(path) as z:
            current = (z["family_id"], z["candidate_id"], z["replication_id"])
            if ids is None:
                ids = current
            elif not all(np.array_equal(a, b) for a, b in zip(ids, current)):
                raise ValueError(f"{path} has a different row order")
            for key in z.files:
                if key.startswith(("pred__", "off__")):
                    sums[key] = sums.get(key, 0.) + z[key].astype(np.float64)
            if "draws" in z.files:
                draws.append(z["draws"].astype(np.float64))
    point = {k: v/len(files) for k, v in sums.items()}
    pooled = np.stack(draws, 1).reshape(-1, draws[0].shape[1], 3) if draws else None
    return point, pooled, ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--members", type=Path, required=True, help="output directory of predict.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--levels-per-half", type=int, default=4096)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    point, pooled, ids = combine(args.members/"validation")
    validation = load_split(args.data/"tensors"/"validation.npz", "validation")
    if not np.array_equal(ids[0], validation.metadata["family_id"]):
        raise ValueError("validation predictions do not follow the validation tensor order")
    residuals = conformal_residuals(pooled.mean(0), outcome_matrix(validation))
    np.save(args.out/"conformal_residuals.npy", residuals)
    for split in args.splits:
        point, pooled, ids = combine(args.members/split)
        widened = widen(pooled, residuals, args.levels_per_half)
        quantiles = np.moveaxis(np.quantile(widened, QUANTILE_LEVELS, axis=0), 0, -1)
        arrays = {**{k: v.astype(np.float32) for k, v in point.items()},
                  "draw_mean": pooled.mean(0).astype(np.float32), "quantiles": quantiles.astype(np.float32),
                  "quantile_levels": QUANTILE_LEVELS, "members": np.array(len(member_files(args.members/split))),
                  "family_id": ids[0], "candidate_id": ids[1], "replication_id": ids[2]}
        np.savez_compressed(args.out/f"{split}.npz", **arrays)
        print(f"{split}: {pooled.shape[0]} pooled draws, widening SD {residuals.std(0).round(5).tolist()}", flush=True)


if __name__ == "__main__":
    main()
