# HMC-WM: Human–Machine Coupled World Model

Code for the paper

> **A Human–Machine Coupled World Model for Fatigue-Aware Shop-Floor Scheduling in Human-Centric Manufacturing.**
> *Journal of Manufacturing Systems* (under review).

HMC-WM predicts, for every candidate schedule evaluated at a decision point, the production progress and the
fatigue trajectory of each worker over the next six slots, together with a calibrated predictive distribution. It
combines

- a **schedule-conditioned relational backbone**, in which the candidate schedule rewires the commitments between
  workers, AGVs, gantries, machines and operations slot by slot;
- a **mechanism layer** with exposure-driven fatigue accumulation and recovery, semi-Markov operation phases and
  anchored progress;
- **RN-FEC**, the reference-normalized fatigue–efficiency coupling, which feeds back only the schedule-induced change
  in efficiency relative to the decision point;
- a **candidate-contrastive effect head**, trained on the differences between candidates of the same decision state;
- a **stochastic rollout module** with **PLUP** (persistent latent uncertainty propagation): worker-level parameter
  perturbations and a crew-level posterior inferred from the fatigue-proxy history, followed by conformal widening.

This repository contains the model, training, inference, evaluation and the statistical tests used in the paper.
The data, the trained ensemble and all prediction files are released separately as **HMC-Bench** (see below).

## Installation

Python ≥ 3.10 with PyTorch ≥ 2.1 (a CUDA build is recommended for training and inference).

```bash
git clone https://github.com/hzhengrd/HMC-WM.git
cd HMC-WM
pip install -r requirements.txt
```

## Data: HMC-Bench

Download HMC-Bench from Zenodo (DOI: *to be added on publication*) and unpack it, e.g. to `HMC-Bench/`:

```
HMC-Bench/
├── tensors/                 train, validation and the four test conditions (.npz), native_events.npz
├── family_table.json        split, cross-fitting fold and replications of every decision state
├── weights/                 the 60 ensemble members (3 folds x 20 seeds) and crew_filter.json
└── predictions/
    ├── hmcwm/               ensemble predictions of HMC-WM (validation and test) and the conformal residuals
    ├── ablations/<split>/   ensemble predictions of the ablated models
    └── baselines/<split>/   predictions of the learned baselines, the dispatching rules and the digital-twin reference
```

Planar positions are given in a rescaled frame. Each sample is one candidate schedule of one decision state ("family": 8 candidates, 2 replications each in the
test sets). The array layout is defined in [`hmcwm/contract.py`](hmcwm/contract.py) and documented in the HMC-Bench
README. The four test conditions are `test_iid`, `test_parameter_ood` (shifted worker parameters),
`test_mechanism_ood` (a different fatigue law) and `test_sensor_ood` (degraded fatigue sensing).

## Reproducing the results

**1. Evaluate the released predictions** (CPU, a few minutes). This prints the point, uncertainty and ablation
results of the paper and writes all numbers, including the bootstrap intervals and the Holm-adjusted tests, to a
JSON file:

```bash
python scripts/evaluate.py --data HMC-Bench --out results.json
```

**2. Regenerate the HMC-WM predictions from the released weights** (GPU). `predict.py` runs every member, including
the feedback-off intervention and 1024 PLUP draws per member; `aggregate.py` averages the members, pools the draws and
applies the conformal widening fitted on the validation residuals:

```bash
for split in validation test_iid test_parameter_ood test_mechanism_ood test_sensor_ood; do
    python scripts/predict.py --data HMC-Bench --split $split --out member_predictions
done
python scripts/aggregate.py --data HMC-Bench --members member_predictions --out HMC-Bench/predictions/hmcwm \
    --splits validation test_iid test_parameter_ood test_mechanism_ood test_sensor_ood
python scripts/evaluate.py --data HMC-Bench --out results.json
```

On one RTX 4090 a member takes about seven minutes per test split; `--members` restricts a run to a subset, so
members can be distributed over several GPUs. On an RTX 4090 with PyTorch 2.7 the regenerated predictions are
bit-identical to the released ones. On other GPUs the point outputs agree to about 1e-6, while the sampled rollouts
(which contain discrete completion events) differ draw by draw but have the same distribution.

**3. Retrain the ensemble** (GPU). One member trains the point model for 160 epochs (stochastic weight averaging over
the last 40) and then the stochastic rollout module for 150 epochs:

```bash
for fold in 0 1 2; do
  for i in $(seq 0 19); do
    seed=$((4101 + 3*i))
    python scripts/train.py --data HMC-Bench --fold $fold --seed $seed --out runs/coupled_f${fold}_s${seed}
  done
done
cp HMC-Bench/weights/crew_filter.json runs/
python scripts/predict.py --data HMC-Bench --weights runs --split test_iid --out member_predictions
```

The ablations of the paper are trained with `--variant` (`typed`, `typed_no_plan`, `typed_no_effect`,
`coupled_no_relational_effect`, `coupled_no_resource`, `coupled_no_phase`, `coupled_no_feedback`).
Training is seeded and deterministic on a given GPU and software stack; across hardware or library versions a
retrained ensemble reproduces the reported results statistically rather than bit for bit, which is why the trained
weights are released.

## Candidate schedules

`hmcwm/candidates.py` is the generator that built the eight candidate schedules of every HMC-Bench decision point and
of the closed-loop experiments. From the dispatches that are feasible at a decision point it builds K candidates over
a T-slot horizon that differ in the worker and transport mode assigned to a target operation, in its start time, in
whether a fatigued worker rests first, and in which operations run concurrently (Appendix of the paper).
`plan_tensors` converts a candidate into the schedule tensors that HMC-WM reads, so new candidate sets can be
evaluated with the released models:

```bash
python scripts/candidates_example.py
```

`generate_with_fallback` reproduces the rolling-horizon use in the closed-loop experiments (no target operation first,
then each feasible operation as target, with sets of 8, 6 and 4 candidates).

## Code overview

| Module | Content |
| --- | --- |
| `hmcwm/model.py` | HMC-WM point model: relational backbone, mechanism layer, RN-FEC, candidate-effect head, ablation variants |
| `hmcwm/stochastic.py` | Stochastic rollout module, PLUP worker-level perturbations, energy-score and replication-anchor losses |
| `hmcwm/crew_filter.py` | Crew-level posterior of PLUP (Kalman filter of the fatigue proxy on a grid of crew factors) |
| `hmcwm/objectives.py` | Point-model objectives: state terms, outcome terms, candidate-contrastive and regret terms |
| `hmcwm/evaluation.py` | Decision outcomes, candidate-effect error and regret, conformal widening, coverage and quantile loss, bootstrap, Holm |
| `hmcwm/candidates.py` | Candidate-schedule generator of HMC-Bench and conversion of candidates to schedule tensors |
| `hmcwm/data.py` | HMC-Bench access, cross-fitting folds, replication views, native timing events |
| `hmcwm/preprocessing.py`, `tensors.py`, `targets.py`, `splits.py`, `layers.py`, `training.py` | Supporting utilities |
| `scripts/train.py`, `predict.py`, `aggregate.py`, `evaluate.py` | Training, inference, ensembling and evaluation |
| `scripts/candidates_example.py` | Generating and tensorizing the candidates of one decision point |

The production simulator used to collect HMC-Bench is not part of this release.

## Citation

```bibtex
@article{hmcwm,
  title   = {A Human--Machine Coupled World Model for Fatigue-Aware Shop-Floor Scheduling in Human-Centric Manufacturing},
  journal = {Journal of Manufacturing Systems},
  year    = {2026},
  note    = {Under review}
}
```

## License

Released under the MIT License (see [LICENSE](LICENSE)).
