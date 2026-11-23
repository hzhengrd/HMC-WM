"""Train one HMC-WM member: the point model (with SWA) and then the stochastic rollout module.

The paper ensemble has 60 members: cross-fitting folds 0-2 x seeds 4101, 4104, ..., 4158 (4101 + 3i).

  python scripts/train.py --data HMC-Bench --fold 0 --seed 4101 --out runs/coupled_f0_s4101
  python scripts/train.py --data HMC-Bench --fold 0 --seed 4101 --variant coupled_no_feedback --out runs/...
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmcwm.data import (NativeTimingEvents, Repository, canonical_view, full_replication_effect_targets,  # noqa: E402
                        full_replication_outcome_std, native_timing_loss, replication_view)
from hmcwm.model import HMCWM, VARIANTS                                            # noqa: E402
from hmcwm.objectives import fit_reference, point_loss, target_consequences       # noqa: E402
from hmcwm.preprocessing import InputPreprocessor                                 # noqa: E402
from hmcwm.stochastic import JointTrajectoryProbe, energy_score_loss, paired_replication_scale_loss  # noqa: E402
from hmcwm.tensors import grouping_tensors, model_tensors                         # noqa: E402
from hmcwm.training import WeightAverage, deterministic_setup, family_batches     # noqa: E402

SETTINGS = {
    "d_model": 96,
    "epochs": 160,
    "swa_start_epoch": 121,
    "families_per_batch": 4,
    "learning_rate": 1e-3,
    "effect_learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "gradient_clip": 5.0,
    "native_timing_loss_weight": .35,
    "native_high_fatigue_multiplier": 4.0,
    "joint_epochs": 150,
    "joint_families_per_batch": 8,
    "joint_learning_rate": 2e-3,
    "joint_train_draws": 8,
    "joint_outcome_weight": .5,
    "joint_variance_anchor_weight": 1.0,
    "stochastic_forward_batch_limit": 1024,
    "anchor_pooling": "log",
}
NO_EFFECT_VARIANTS = {"typed_no_effect", "typed_no_plan", "coupled_no_relational_effect"}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1))


def train_point_model(model, optimization, preprocessor, reference, events, settings, seed, device, variant):
    effect_targets = full_replication_effect_targets(optimization, preprocessor, target_consequences)
    effect_parameters = model.effect_parameters()
    effect_ids = {id(p) for p in effect_parameters}
    dynamics_parameters = [p for p in model.parameters() if id(p) not in effect_ids]
    optimizer = torch.optim.AdamW([
        {"params": dynamics_parameters, "lr": settings["learning_rate"]},
        {"params": effect_parameters, "lr": settings["effect_learning_rate"]},
    ], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings["epochs"], eta_min=settings["learning_rate"]*.1)
    average = WeightAverage()
    for epoch in range(1, settings["epochs"]+1):
        model.train()
        view, rows = replication_view(optimization, epoch, seed)
        view_targets = effect_targets[rows]
        losses = []
        for indices in family_batches(view, settings["families_per_batch"], shuffle=True, seed=seed+epoch):
            x, y = model_tensors(view, indices, device, preprocessor=preprocessor)
            metadata = grouping_tensors(view, indices, device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss, _ = point_loss(prediction, x, y, metadata, reference, use_effect=variant not in NO_EFFECT_VARIANTS,
                                 effect_target=torch.as_tensor(view_targets[indices], device=device))
            physiological_eta, realized_eta, mask = events.targets(view, indices, device)
            loss = loss + settings["native_timing_loss_weight"]*native_timing_loss(
                prediction, physiological_eta, realized_eta, mask,
                high_fatigue_multiplier=settings["native_high_fatigue_multiplier"])
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite point loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dynamics_parameters, settings["gradient_clip"], error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(effect_parameters, settings["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        if epoch >= settings["swa_start_epoch"]:
            average.update(model)
        print(f"point epoch {epoch}/{settings['epochs']} loss {np.mean(losses):.5g}", flush=True)
    model.load_state_dict(average.state)
    return model


def train_stochastic_module(model, optimization, preprocessor, reference, settings, seed, device, variant):
    model.requires_grad_(False).eval()
    std, precise = full_replication_outcome_std(optimization, preprocessor)
    joint = JointTrajectoryProbe(settings["d_model"], variant).to(device)
    optimizer = torch.optim.Adam(joint.parameters(), lr=settings["joint_learning_rate"])
    steps = 0
    for epoch in range(1, settings["joint_epochs"]+1):
        view, rows = replication_view(optimization, 20000+epoch, seed)
        view_std, view_precise = std[rows], precise[rows]
        losses = []
        for indices in family_batches(view, settings["joint_families_per_batch"], shuffle=True,
                                      seed=seed+20000+epoch):
            x, y = model_tensors(view, indices, device, preprocessor=preprocessor)
            with torch.no_grad():
                deterministic = model(x)
            metadata = grouping_tensors(view, indices, device)
            _, group_index = torch.unique(metadata["replication_id"], sorted=True, return_inverse=True)
            optimizer.zero_grad(set_to_none=True)
            draws = joint.sample(model, x, deterministic, settings["joint_train_draws"],
                                 seed=seed*100000+epoch*1000+steps, group_index=group_index,
                                 forward_batch_limit=settings["stochastic_forward_batch_limit"])
            energy = energy_score_loss(draws, y, x, reference, outcome_weight=settings["joint_outcome_weight"])
            anchor = paired_replication_scale_loss(
                draws, y, x, metadata, reference,
                full_replication_std=torch.as_tensor(view_std[indices], device=device),
                precise=torch.as_tensor(view_precise[indices], device=device), pooling=settings["anchor_pooling"])
            loss = energy + settings["joint_variance_anchor_weight"]*anchor
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite stochastic-module loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(joint.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            steps += 1
        print(f"stochastic epoch {epoch}/{settings['joint_epochs']} loss {np.mean(losses):.5g}", flush=True)
    return joint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="HMC-Bench root")
    ap.add_argument("--fold", type=int, required=True, choices=(0, 1, 2))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", default="coupled", choices=VARIANTS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, help="override the point-model epochs (for a quick test)")
    ap.add_argument("--joint-epochs", type=int, help="override the stochastic-module epochs")
    args = ap.parse_args()
    settings = dict(SETTINGS)
    if args.epochs:
        settings["epochs"], settings["swa_start_epoch"] = args.epochs, max(1, args.epochs - 39)
    if args.joint_epochs is not None:
        settings["joint_epochs"] = args.joint_epochs
    elif not args.variant == "coupled":
        settings["joint_epochs"] = 2
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    torch.set_num_threads(2)
    deterministic_setup(args.seed)
    repository = Repository(args.data)
    optimization, _ = repository.fold_partition(repository.load("train"), args.fold)
    canonical, _ = canonical_view(optimization)
    events = NativeTimingEvents(args.data/"tensors"/"native_events.npz")
    preprocessor = InputPreprocessor.fit_train_only(canonical)
    reference = fit_reference(canonical)
    proxy = preprocessor.channels["human_observation"].index(14)
    model_args = {"d_model": settings["d_model"], "variant": args.variant,
                  "proxy_mean": float(preprocessor.means["human_observation"][proxy]),
                  "proxy_scale": float(preprocessor.scales["human_observation"][proxy]),
                  "position_stats": reference["position_stats"], "effect_scales": reference["effect_scales"]}
    model = HMCWM(**model_args).to(args.device)
    model = train_point_model(model, optimization, preprocessor, reference, events, settings, args.seed,
                              args.device, args.variant)
    torch.save({"state_dict": model.state_dict(), "model_args": model_args}, args.out/"point.pt")
    joint = train_stochastic_module(model, optimization, preprocessor, reference, settings, args.seed,
                                    args.device, args.variant)
    torch.save(joint.state_dict(), args.out/"stochastic.pt")
    write_json(args.out/"preprocessor.json", preprocessor.to_json())
    write_json(args.out/"reference.json", reference)
    write_json(args.out/"member.json", {"name": args.out.name, "variant": args.variant, "fold": args.fold,
                                        "seed": args.seed, "settings": settings})
    print(f"done in {time.time()-start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
