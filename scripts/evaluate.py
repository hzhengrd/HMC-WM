"""Reproduce the test results of the paper from the released (or regenerated) predictions.

Point metrics per decision state (candidate-effect MAE and selection regret for progress, mean and peak fatigue; top-1
rate), paired differences of HMC-WM to every baseline with stratified family-bootstrap 95% intervals, Holm-adjusted
p-values over all learned and model-based baselines, predictive coverage / width / quantile loss, the ablations and
the feedback-off intervention.

  python scripts/evaluate.py --data HMC-Bench --out results.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmcwm.contract import TEST_SPLITS                                            # noqa: E402
from hmcwm.data import load_split                                                 # noqa: E402
from hmcwm.evaluation import (bootstrap_p_value, decision_outcomes, family_metrics, holm,  # noqa: E402
                              quantile_report, stratified_bootstrap, summarize_family_metrics)
from hmcwm.splits import bootstrap_groups                                         # noqa: E402
from hmcwm.targets import outcome_matrix                                          # noqa: E402

LEARNED = ("gns", "transformer_v9", "transformer", "lstm", "rssm", "transformer_mcd", "gbm_v9", "lgbm", "xgb",
           "catboost", "rf", "effect_gbm", "tabpfn", "adaboost", "gp", "cqr_lgbm")
MECHANISTIC = ("analytic_nominal", "particle_filter")
RULES = ("rule_max_dispatch", "rule_least_fatigue", "rule_dispatch_then_fatigue", "rule_least_loaded",
         "rule_capable_first", "rule_fatigue_threshold_rest", "rule_fatigue_budget")
REFERENCES = ("twin_reference",)
ABLATIONS = ("typed_no_plan", "typed_no_effect", "typed", "coupled_no_relational_effect", "coupled_no_resource",
             "coupled_no_phase", "coupled_no_feedback")
METRICS = (("progress_effect", "effect_mae", 0), ("fatigue_mean_effect", "effect_mae", 1),
           ("fatigue_peak_effect", "effect_mae", 2), ("regret", "regret", 0))


def aligned(path, batch):
    """Load a prediction file and reorder its rows to the tensor order of the split."""
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    key = lambda f, c, r: list(zip(f.tolist(), c.tolist(), r.tolist()))
    position = {k: i for i, k in enumerate(key(d["family_id"], d["candidate_id"], d["replication_id"]))}
    index = np.array([position[k] for k in key(batch.metadata["family_id"], batch.metadata["candidate_id"],
                                                batch.metadata["replication_id"])])
    return {k: (v[index] if np.ndim(v) and len(v) == len(d["family_id"]) else v) for k, v in d.items()}


def ensemble_outcomes(d, batch, prefix="pred__"):
    return decision_outcomes({k[len(prefix):]: v for k, v in d.items() if k.startswith(prefix)}, batch)


def analyse_split(data, split):
    batch = load_split(data/"tensors"/f"{split}.npz", split)
    truth = outcome_matrix(batch)
    family, candidate = batch.metadata["family_id"], batch.metadata["candidate_id"]
    fids = np.unique(family)
    groups = bootstrap_groups(batch, fids, by_band=split == "test_iid")
    group_of = dict(zip(fids.tolist(), groups.tolist()))
    root = data/"predictions"
    hmcwm = aligned(root/"hmcwm"/f"{split}.npz", batch)
    preds = {"hmcwm": ensemble_outcomes(hmcwm, batch), "hmcwm_feedback_off": ensemble_outcomes(hmcwm, batch, "off__")}
    for variant in ABLATIONS:
        path = root/"ablations"/split/f"{variant}.npz"
        if path.exists():
            preds[variant] = ensemble_outcomes(aligned(path, batch), batch)
    quantiles = {"hmcwm": hmcwm["quantiles"]}
    path = root/"ablations"/split/"without_plup.npz"
    if path.exists():
        quantiles["hmcwm_without_plup"] = aligned(path, batch)["quantiles"]
    for name in LEARNED + MECHANISTIC + RULES + REFERENCES:
        path = root/"baselines"/split/f"{name}.npz"
        if not path.exists():
            continue
        d = aligned(path, batch)
        preds[name] = d["predicted_outcomes"]
        if "quantiles" in d:
            assert np.allclose(d["quantile_levels"], [.05, .1, .25, .5, .75, .9, .95])
            quantiles[name] = d["quantiles"]
    rows = {}
    for name, p in preds.items():
        need = slice(1, 3) if name in MECHANISTIC else slice(0, 3)
        ok = [f for f in fids if np.isfinite(p[family == f, need]).all()]
        keep = np.isin(family, ok)
        rows[name] = family_metrics(np.nan_to_num(p[keep]), truth[keep], family[keep], candidate[keep])

    def contrast(left, right, metric):
        common = [f for f in fids if int(f) in rows[left] and int(f) in rows[right]]
        delta = np.array([rows[left][int(f)][metric] - rows[right][int(f)][metric] for f in common])
        return stratified_bootstrap(delta, np.array([group_of[f] for f in common]))

    summary = {name: summarize_family_metrics(r) for name, r in rows.items()}
    for name in MECHANISTIC:
        if name in summary:
            summary[name]["effect_mae"][0] = summary[name]["regret"][0] = None
            summary[name]["top1"] = None
    contrasts = {f"hmcwm_minus_{name}": {"effect_mae": contrast("hmcwm", name, "effect_mae"),
                                         "regret": contrast("hmcwm", name, "regret")}
                 for name in preds if name != "hmcwm"}
    uncertainty = {name: quantile_report(q, truth) for name, q in quantiles.items()}
    family_rows = {name: {int(f): {k: v.tolist() for k, v in r.items()} for f, r in rows_.items()}
                   for name, rows_ in rows.items()}
    return {"families": int(len(fids)), "summary": summary, "contrasts": contrasts, "uncertainty": uncertainty,
            "family_metrics": family_rows, "groups": {int(k): int(v) for k, v in group_of.items()}}


def multiple_comparisons(results):
    """HMC-WM minus each learned / model-based baseline: 4 metrics x 4 test conditions, Holm over all tests."""
    tests = []
    for split, r in results.items():
        fm, groups = r["family_metrics"], r["groups"]
        for name in LEARNED + MECHANISTIC:
            if name not in fm:
                continue
            common = sorted(set(fm["hmcwm"]) & set(fm[name]), key=str)
            g = np.array([groups[f] for f in common])
            for label, key, i in METRICS:
                delta = np.array([fm["hmcwm"][f][key][i] - fm[name][f][key][i] for f in common])
                mean, p = bootstrap_p_value(delta, g)
                tests.append({"split": split, "baseline": name, "metric": label, "mean": mean, "p": p})
    for test, adjusted in zip(tests, holm([t["p"] for t in tests])):
        test["p_holm"] = float(adjusted)
    summary = {label: {"better_holm": sum(t["mean"] < 0 and t["p_holm"] < .05 for t in tests if t["metric"] == label),
                       "worse_holm": sum(t["mean"] > 0 and t["p_holm"] < .05 for t in tests if t["metric"] == label),
                       "tests": sum(t["metric"] == label for t in tests)} for label, _, _ in METRICS}
    return {"tests": tests, "summary": summary}


def print_tables(results):
    print("\nCandidate-effect MAE (progress, mean fatigue, peak fatigue), progress regret, top-1")
    for split, r in results.items():
        print(f"\n[{split}] {r['families']} decision states")
        for name, s in sorted(r["summary"].items(), key=lambda kv: (kv[0] != "hmcwm", kv[0])):
            fmt = lambda v, d: "   -   " if v is None else f"{v:.{d}f}"
            e = s["effect_mae"]
            print(f"  {name:30s} {fmt(e[0], 4)} {fmt(e[1], 5)} {fmt(e[2], 4)}  {fmt(s['regret'][0], 4)}  "
                  f"{fmt(s['top1'], 2)}")
    print("\nPredictive uncertainty: 80% coverage / mean quantile loss x 1e3 (progress, mean fatigue, peak fatigue)")
    for split, r in results.items():
        print(f"\n[{split}]")
        for name, u in r["uncertainty"].items():
            cells = [f"{u[o]['coverage_80']:.2f}/{1e3*u[o]['quantile_loss']:.2f}" if o in u else "   -   "
                     for o in ("progress_gain", "fatigue_mean", "fatigue_peak")]
            print(f"  {name:30s} " + "  ".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results.json"))
    ap.add_argument("--splits", nargs="+", default=list(TEST_SPLITS))
    args = ap.parse_args()
    results = {split: analyse_split(args.data, split) for split in args.splits}
    comparisons = multiple_comparisons(results)
    print_tables(results)
    print("\nHolm-adjusted comparisons with the learned and model-based baselines (better / worse / tests):")
    for label, s in comparisons["summary"].items():
        print(f"  {label:22s} {s['better_holm']:3d} / {s['worse_holm']:3d} / {s['tests']}")
    args.out.write_text(json.dumps({"splits": results, "multiple_comparisons": comparisons}, indent=1,
                                   default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"\nwritten {args.out}")


if __name__ == "__main__":
    main()
