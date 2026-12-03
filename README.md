# HMC-WM: Human–Machine Coupled World Model

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg" alt="PyTorch 2.1+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Journal-JMS%20%28Under%20Review%29-informational.svg" alt="Journal: JMS (Under Review)">
</p>


Official implementation of **HMC-WM**, accompanying the paper:

> **A Human–Machine Coupled World Model for Fatigue-Aware Shop-Floor Scheduling in Human-Centric Manufacturing**  
> Hao Zheng, Weiyao Cheng, Xiao Li\*, Nianmin Zhang, Jintao Xue, Yaning Zhang, and Bolun Wang  
> *Journal of Manufacturing Systems* (Under Review)

---

## Overview

<img src="assets/fig1.png" alt="Conceptual Overview of HMC-WM" width="100%">

**HMC-WM** is a schedule-conditioned world model for online counterfactual evaluation in fatigue-aware shop-floor scheduling. Given observable shop-floor history and a set of candidate schedules at decision point $t$, HMC-WM predicts slot-by-slot production progress and per-worker fatigue trajectories over the lookahead horizon together with calibrated predictive distributions—without requiring pre-calibrated worker physiological parameters or retraining across downstream scheduling objectives.

### Architecture & Core Components

<img src="assets/fig2.png" alt="Architecture of HMC-WM" width="100%">

- **Schedule-conditioned typed relational backbone:** Reconfigures soft operation–resource–worker commitment graphs slot by slot under each candidate schedule $\Pi_{k,h}$ across workers, AGVs, overhead gantry cranes, machines, and operations.
- **Hybrid human–machine dynamics layer:** Combines learned state-dependent rates with physical laws for exposure-driven fatigue accumulation and recovery, semi-Markov operation phases, anchored progress advance, and completion release.
- **Reference-normalized fatigue–efficiency coupling (RN-FEC):** Normalizes predicted efficiency by the decision-point baseline so that only schedule-induced efficiency changes modulate task durations, preventing double counting while isolating fatigue supervision via stop-gradient.
- **Candidate-contrastive effect head:** Applies temporal self-attention and a Transformer encoder over detached per-operation trajectories to refine within-family contrasts among competing schedules.
- **Calibrated stochastic rollout module & PLUP:** Pairs structured slot-wise process noise with *Persistent Latent-Parameter Uncertainty Propagation (PLUP)*—combining worker-level deviations and a crew-level posterior inferred via online Kalman filtering—followed by split conformal calibration.

### Key Results on HMC-Bench

- **Counterfactual ranking accuracy:** Outperforms 18 learned and mechanistic predictors and 7 dispatching rules across IID and shifted regimes, cutting in-distribution progress-effect error ($\mathrm{EffMAE}$) by **29%** and selection regret by **53%** relative to the strongest baselines.
- **Shift-robust fatigue uncertainty:** Uniquely keeps nominal 80% interval coverage above 70% for both mean (**75%**) and peak (**83%**) fatigue under worker-parameter shift, where standard uncertainty baselines drop to **5–58%** on mean fatigue.
- **Zero-retraining generality & real-time speed:** One trained model serves priority-adaptive selection, fatigue-constrained selection, shortlist screening for existing dispatchers (**−33%** utility regret), and closed-loop rolling-horizon control, evaluating an eight-candidate family in **58 ms** per model (**3.5 s** for the 60-model ensemble) versus **1,329 s** for a single physics-simulator replication on the same workstation.

This repository contains the model implementation, candidate-schedule generator, training and inference scripts, evaluation pipeline, and statistical tests. The dataset, trained ensemble weights, and released predictions are packaged separately as **HMC-Bench** (see below).

---

## Installation

Requires **Python ≥ 3.10** and **PyTorch ≥ 2.1** (a CUDA-enabled PyTorch build is recommended for training and inference).

```bash
git clone [https://github.com/hzhengrd/HMC-WM.git](https://github.com/hzhengrd/HMC-WM.git)
cd HMC-WM
pip install -r requirements.txt
```

---

## Dataset & Weights: HMC-Bench

Download **HMC-Bench** from Zenodo *(DOI to be added upon publication)* and unpack it into `HMC-Bench/`:

```text
HMC-Bench/
├── tensors/                 Train, validation, and four test splits (.npz), native_events.npz
├── family_table.json        Split, cross-fitting fold, and replication metadata for each decision state
├── weights/                 60 trained ensemble members (3 folds × 20 seeds) and crew_filter.json
└── predictions/
    ├── hmcwm/               Ensemble predictions of HMC-WM (validation and test) and conformal residuals
    ├── ablations/<split>/   Ensemble predictions of all ablated variants
    └── baselines/<split>/   Predictions of all 18 baselines, 7 dispatching rules, and the digital-twin reference
```

Planar positions are stored in a rescaled shop-floor frame. Each decision family contains $K = 8$ distinct candidate schedules from a shared initial state ($R = 2$ replications per candidate in the test splits). Tensor layouts are defined in [`hmcwm/contract.py`](hmcwm/contract.py) and documented in the HMC-Bench README. The four test splits correspond to:

- `test_iid` — in-distribution crews (143 families)
- `test_parameter_ood` — worker-parameter shift / less resilient crews (48 families)
- `test_mechanism_ood` — fatigue-mechanism shift / piecewise-quadratic law & linear recovery (48 families)
- `test_sensor_ood` — degraded sensing / elevated occlusion and camera dropout (48 families)

---

## Reproducing Paper Results

### 1. Evaluate Released Predictions *(CPU, a few minutes)*

Reproduces all point, uncertainty, and ablation metrics reported in the paper—including stratified family-bootstrap 95% confidence intervals and Holm-adjusted significance tests—and saves them to `results.json`:

```bash
python scripts/evaluate.py --data HMC-Bench --out results.json
```

### 2. Regenerate HMC-WM Predictions from Released Weights *(GPU)*

`predict.py` runs each ensemble member (including the test-time RN-FEC-off intervention and $S = 1{,}024$ PLUP draws per member); `aggregate.py` averages point predictions, pools stochastic draws, and applies split conformal widening fitted on validation residuals:

```bash
for split in validation test_iid test_parameter_ood test_mechanism_ood test_sensor_ood; do
    python scripts/predict.py --data HMC-Bench --split "$split" --out member_predictions
done

python scripts/aggregate.py \
    --data HMC-Bench \
    --members member_predictions \
    --out HMC-Bench/predictions/hmcwm \
    --splits validation test_iid test_parameter_ood test_mechanism_ood test_sensor_ood

python scripts/evaluate.py --data HMC-Bench --out results.json
```

> **Runtime & determinism note:** On a single RTX 4090, one ensemble member takes ~7 minutes per test split; pass `--members` to shard across multiple GPUs. On an RTX 4090 with PyTorch 2.7, regenerated predictions are bit-identical to the released files. Across other GPUs, point predictions agree to ~`1e-6`, while sampled rollouts (which include discrete completion events) match distributionally.

### 3. Retrain the Full Ensemble or Ablations *(GPU)*

Each member trains the deterministic point model for 160 epochs (weight averaging over the last 40 epochs) followed by the stochastic rollout module for 150 epochs:

```bash
for fold in 0 1 2; do
  for i in $(seq 0 19); do
    seed=$((4101 + 3*i))
    python scripts/train.py --data HMC-Bench --fold "$fold" --seed "$seed" --out "runs/coupled_f${fold}_s${seed}"
  done
done

cp HMC-Bench/weights/crew_filter.json runs/
python scripts/predict.py --data HMC-Bench --weights runs --split test_iid --out member_predictions
```

To train any ablation variant reported in the paper, pass `--variant` with one of:
`typed`, `typed_no_plan`, `typed_no_effect`, `coupled_no_relational_effect`, `coupled_no_resource`, `coupled_no_phase`, `coupled_no_feedback`.

Training is seeded and deterministic on a fixed GPU and software stack; across hardware or library versions, retrained ensembles reproduce all reported results statistically rather than bit for bit, which is why the trained checkpoints are also released.

---

## Candidate-Schedule Generator

[`hmcwm/candidates.py`](hmcwm/candidates.py) implements the deterministic candidate-schedule generator used in both HMC-Bench and the closed-loop rolling-horizon experiments (Appendix B of the Supplementary Material). Given dispatch feasibility and the latest fatigue-proxy readings at decision point $t$, it builds $K = 8$ deduplicated $T$-slot candidates varying worker assignment, transport mode (worker-only vs. AGV-assisted), start time, planned rest reservations, and concurrent dispatches around a target operation.

`plan_tensors` converts candidate schedules into the input tensors read by HMC-WM, and `generate_with_fallback` reproduces the closed-loop rolling-horizon fallback across pool sizes of 8, 6, and 4 candidates. Run the standalone example with:

```bash
python scripts/candidates_example.py
```

---

## Repository Structure

| Module / Script | Description |
| --- | --- |
| `hmcwm/model.py` | HMC-WM point model: relational backbone, hybrid dynamics layer, RN-FEC, contrastive effect head, and ablation variants |
| `hmcwm/stochastic.py` | Stochastic rollout module, PLUP worker-level perturbations, energy-score and replication-anchor losses |
| `hmcwm/crew_filter.py` | Online Kalman filter over crew log-rate shifts for PLUP |
| `hmcwm/objectives.py` | Multi-term point-model losses (state, outcome, candidate-contrastive, and regret) |
| `hmcwm/evaluation.py` | Decision outcomes, $\mathrm{EffMAE}$, selection regret, conformal widening, coverage, quantile loss, bootstrap, and Holm tests |
| `hmcwm/candidates.py` | Deterministic candidate-schedule generator and tensorization utilities |
| `hmcwm/data.py` | HMC-Bench loader, cross-fitting folds, replication views, and native task-timing events |
| `hmcwm/preprocessing.py`, `tensors.py`, `targets.py`, `splits.py`, `layers.py`, `training.py` | Core data, tensor, layer, and training utilities |
| `scripts/train.py`, `predict.py`, `aggregate.py`, `evaluate.py` | End-to-end training, inference, ensembling, and evaluation CLI |
| `scripts/candidates_example.py` | Example script for generating and tensorizing candidate schedules at one decision point |

*Note: Proprietary 3D industrial CAD assets and the NVIDIA Isaac Sim production simulator used to collect HMC-Bench are not part of this release.*

---

## Citation

If you find this code or HMC-Bench useful in your research, please cite:

```bibtex
@article{zheng2026hmcwm,
  author  = {Zheng, Hao and Cheng, Weiyao and Li, Xiao and Zhang, Nianmin and Xue, Jintao and Zhang, Yaning and Wang, Bolun},
  title   = {A Human--Machine Coupled World Model for Fatigue-Aware Shop-Floor Scheduling in Human-Centric Manufacturing},
  journal = {Journal of Manufacturing Systems},
  year    = {2026},
  note    = {Under review}
}
```

## Acknowledgments

This work was supported by the HKU Seed Fund for Collaborative Research (Ref. no. 2407102267) and the Innovation and Technology Fund (Ref. nos. TP/041/24LP and GHP/321/22SZ), with equipment support from the CI3 Lab, Department of Civil Engineering, The University of Hong Kong.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
