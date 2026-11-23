"""Run the HMC-WM ensemble on one HMC-Bench split.

For every member it writes <out>/<split>/<member>.npz with the point outputs that determine the decision outcomes, the
same outputs with the fatigue-efficiency feedback switched off, and S process draws of the three outcomes under PLUP.

  python scripts/predict.py --data HMC-Bench --split test_iid --out predictions
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmcwm import crew_filter                                                     # noqa: E402
from hmcwm.data import Repository, load_split                                     # noqa: E402
from hmcwm.evaluation import compact_outputs, prediction_arrays                   # noqa: E402
from hmcwm.model import HMCWM                                                     # noqa: E402
from hmcwm.preprocessing import InputPreprocessor                                 # noqa: E402
from hmcwm.stochastic import PARAMETER_PRIOR, JointTrajectoryProbe, consequence_samples  # noqa: E402
from hmcwm.tensors import model_tensors                                           # noqa: E402

DRAW_SEED_OFFSET = 190000


def load_member(path, device):
    point = torch.load(path/"point.pt", map_location=device, weights_only=True)
    model = HMCWM(**point["model_args"]).to(device)
    model.load_state_dict(point["state_dict"])
    model.eval()
    joint = JointTrajectoryProbe(point["model_args"]["d_model"], point["model_args"]["variant"]).to(device)
    joint.load_state_dict(torch.load(path/"stochastic.pt", map_location=device, weights_only=True))
    preprocessor = InputPreprocessor.from_json(json.loads((path/"preprocessor.json").read_text()))
    info = json.loads((path/"member.json").read_text())
    return model, joint, preprocessor, info


def crew_posteriors(filter_model, batch, prior_sd=crew_filter.CREW_PRIOR_SD):
    """Crew-level grid posterior of every decision state, from the proxy history shared by its candidates."""
    ids, first = np.unique(batch.metadata["family_id"], return_index=True)
    points, prob = filter_model.posterior(batch.inputs["human_observation"][first], tau=prior_sd)
    return {int(i): (points, prob[k]) for k, i in enumerate(ids)}


def sample_outcomes(model, joint, batch, preprocessor, device, draws, seed, *, crew=None, forward_batch_limit=1024):
    """[draws, rows, 3] outcome draws; draws of one decision state share common random numbers across candidates."""
    outcomes = np.empty((draws, batch.samples, 3), dtype=np.float32)
    joint.eval()
    with torch.no_grad():
        for family_id in np.unique(batch.metadata["family_id"]):
            indices = np.flatnonzero(batch.metadata["family_id"] == family_id)
            x, _ = model_tensors(batch, indices, device, preprocessor=preprocessor)
            deterministic = model(x)
            _, group_index = np.unique(batch.metadata["replication_id"][indices], return_inverse=True)
            sampled = joint.sample(model, x, deterministic, draws, seed=int(seed)*1000000+int(family_id),
                                   group_index=torch.as_tensor(group_index, device=device),
                                   hard_events=joint.variant.startswith("coupled"),
                                   forward_batch_limit=forward_batch_limit,
                                   crew=(crew or {}).get(int(family_id)))
            family_outcomes = consequence_samples(sampled, x)
            if "direct_effect_score" in deterministic:
                score = deterministic["direct_effect_score"]
                family_outcomes = family_outcomes + (score-score.mean(0, keepdim=True)).unsqueeze(0)
            outcomes[:, indices] = family_outcomes.cpu().numpy()
    return outcomes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="HMC-Bench root (tensors/, weights/)")
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", type=Path, help="member directory root (default: <data>/weights)")
    ap.add_argument("--members", nargs="*", help="subset of member names (default: all)")
    ap.add_argument("--draws", type=int, default=1024)
    ap.add_argument("--no-plup", action="store_true", help="process noise only, without parameter perturbations")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    weights = args.weights or args.data/"weights"
    batch = load_split(args.data/"tensors"/f"{args.split}.npz", args.split, labels=False)
    crew = None
    if not args.no_plup:
        filter_path = weights/"crew_filter.json"
        if not filter_path.exists():
            train = Repository(args.data).load("train")
            model, _ = crew_filter.fit(train.inputs["human_observation"], train.metadata["family_id"])
            crew_filter.save(model, filter_path)
        crew = crew_posteriors(crew_filter.load(filter_path), batch)
    names = args.members or sorted(p.name for p in weights.iterdir() if (p/"point.pt").exists())
    out_dir = args.out/args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = out_dir/f"{name}.npz"
        if path.exists():
            continue
        start = time.time()
        model, joint, preprocessor, info = load_member(weights/name, args.device)
        arrays = {"pred__"+k: v for k, v in compact_outputs(prediction_arrays(model, batch, preprocessor,
                                                                            args.device)).items()}
        if model.variant == "coupled":
            model.variant = "coupled_no_feedback"
            off = prediction_arrays(model, batch, preprocessor, args.device)
            model.variant = "coupled"
            arrays.update({"off__"+k: v for k, v in compact_outputs(off).items()})
        if args.draws:
            joint.parameter_prior = None if args.no_plup else dict(PARAMETER_PRIOR)
            arrays["draws"] = sample_outcomes(model, joint, batch, preprocessor, args.device, args.draws,
                                              info["seed"]+DRAW_SEED_OFFSET, crew=crew)
        for key in ("family_id", "candidate_id", "replication_id"):
            arrays[key] = np.asarray(batch.metadata[key])
        np.savez_compressed(path, **arrays)
        print(f"{args.split} {name} {time.time()-start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
