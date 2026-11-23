"""Training objectives of the point model: state likelihood terms, outcome terms and candidate-contrastive terms."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .targets import CONTINUOUS, CATEGORICAL, fit_state_reference, rollout_outcomes

POINT_LOSS_WEIGHTS = {
    "state": 1.0,
    "absolute_consequence": .35,
    "effect_magnitude": .35,
    "effect_centered": .25,
    "effect_ranking": .15,
    "effect_listwise": .35,
    "effect_residual": .45,
    "soft_regret": .15,
    "fatigue_endpoint": .30,
    "high_fatigue_effect": .45,
    "phase_done": .08,
    "event_clock_completion": .12,
    "phase_residual_regularization": .01,
    "resource_residual_regularization": .01,
    "direct_effect_regularization": 3.0,
    "processing_effect_upweight": 1.0,
}


def consequences(prediction, inputs):
    fatigue = prediction["human_bounded_mean"][..., 1]
    return torch.stack([prediction["operation_progress_mean"][:, -1, :, 0].sum(-1)
                        - inputs["operation_history"][:, -1, :, 4].sum(-1),
                        fatigue.mean((1, 2)), fatigue.amax((1, 2))], -1)


def centered_candidate_score(score, family):
    centered = torch.empty_like(score)
    for fid in family.unique():
        mask = family == fid
        centered[mask] = score[mask] - score[mask].mean(0, keepdim=True)
    return centered


def decision_consequences(prediction, inputs, family, *, detach_dynamics=False):
    base = consequences(prediction, inputs)
    if detach_dynamics:
        base = base.detach()
    score = prediction.get("direct_effect_score")
    return base if score is None else base + centered_candidate_score(score, family)


def target_consequences(labels, inputs):
    return consequences({"human_bounded_mean": labels["future_human"][..., 14:17],
                         "operation_progress_mean": labels["future_operation"][..., 4:5]}, inputs)


def fit_reference(train):
    reference = fit_state_reference(train)
    outcomes = rollout_outcomes(train)
    y = np.stack([outcomes[k] for k in ("progress_gain", "fatigue_mean", "fatigue_peak")], -1)
    deltas = []
    for fid in np.unique(train.metadata["family_id"]):
        mask = train.metadata["family_id"] == fid
        values = np.stack([y[mask & (train.metadata["candidate_id"] == c)].mean(0)
                           for c in np.unique(train.metadata["candidate_id"][mask])])
        pairs = np.triu_indices(len(values), 1)
        deltas.extend((values[:, None]-values[None])[pairs])
    reference["effect_scales"] = np.maximum(np.sqrt(np.mean(np.square(deltas), axis=0)), [0.01, .001, .001]).tolist()
    reference["outcome_scales"] = np.maximum(y.std(0), [.01, .001, .001]).tolist()
    reference["position_stats"] = {}
    for k in ("human", "agv", "gantry"):
        x = train.labels["future_"+k][..., :2].astype(np.float64)
        reference["position_stats"][k] = {"mean": x.mean((0, 1, 2)).tolist(),
                                          "scale": np.maximum(x.std((0, 1, 2)), .01).tolist()}
    return reference


def effect_loss(prediction, target, family, candidate, scales):
    terms = []
    for fid in family.unique():
        mask = family == fid
        ids = candidate[mask].unique()
        if len(ids) < 2:
            raise ValueError("effect batches must include complete multi-candidate families")
        p = torch.stack([prediction[mask & (candidate == c)].mean(0) for c in ids])
        y = torch.stack([target[mask & (candidate == c)].mean(0) for c in ids])
        pairs = torch.triu_indices(len(ids), len(ids), 1, device=p.device)
        error = ((p[pairs[0]]-p[pairs[1]])-(y[pairs[0]]-y[pairs[1]]))/scales
        terms.append(F.huber_loss(error, torch.zeros_like(error), delta=1.0))
    return torch.stack(terms).mean()


def centered_effect_loss(prediction, target, family, candidate, scales):
    terms = []
    for fid in family.unique():
        mask = family == fid
        ids = candidate[mask].unique()
        if len(ids) < 2:
            raise ValueError("centered effect batches require complete families")
        p = torch.stack([prediction[mask & (candidate == c)].mean(0) for c in ids])
        y = torch.stack([target[mask & (candidate == c)].mean(0) for c in ids])
        error = ((p-p.mean(0))-(y-y.mean(0)))/scales
        terms.append(F.huber_loss(error, torch.zeros_like(error), delta=1.0))
    return torch.stack(terms).mean()


def processing_priority_centered_effect_loss(prediction, target, inputs, family, candidate,
                                             scales, *, upweight=1.0):
    dispatch = inputs["plan_operation_dispatch"]
    has_dispatch = dispatch.amax((1, 2)) > 0
    dispatch_operation = dispatch.amax(1).argmax(-1)
    current = inputs["operation_history"][:, -1, :, 1:3].sum(-1)
    current_operation = current.argmax(-1)
    operation = torch.where(has_dispatch, dispatch_operation, current_operation)
    is_processing = ((operation % 12) % 2 == 1).to(prediction.dtype)
    row_priority = 1. + (float(upweight)-1.)*is_processing
    rows, priorities = [], []
    for fid in family.unique():
        mask = family == fid
        ids = candidate[mask].unique()
        if len(ids) < 2:
            raise ValueError("centered effect batches require complete families")
        p = torch.stack([prediction[mask & (candidate == c)].mean(0) for c in ids])
        y = torch.stack([target[mask & (candidate == c)].mean(0) for c in ids])
        error = ((p-p.mean(0))-(y-y.mean(0)))/scales
        rows.append(F.huber_loss(error, torch.zeros_like(error), delta=1.0))
        priorities.append(row_priority[mask].mean())
    priority = torch.stack(priorities)
    return (torch.stack(rows)*priority).sum()/priority.sum()


def ranking_loss(prediction, target, family, candidate, scales, margin=.10):
    rows = []
    utility_sign = prediction.new_tensor([1., -1., -1.])
    for fid in family.unique():
        mask = family == fid
        ids = candidate[mask].unique()
        p = torch.stack([prediction[mask & (candidate == c)].mean(0) for c in ids])*utility_sign
        y = torch.stack([target[mask & (candidate == c)].mean(0) for c in ids])*utility_sign
        pairs = torch.triu_indices(len(ids), len(ids), 1, device=p.device)
        pd = (p[pairs[0]]-p[pairs[1]])/scales
        yd = (y[pairs[0]]-y[pairs[1]])/scales
        informative = yd.abs() >= float(margin)
        if informative.any():
            weight = yd.abs().clamp(max=3.)
            value = F.softplus(-yd.sign()*pd)*weight
            rows.append(value[informative].mean())
    return torch.stack(rows).mean() if rows else prediction.sum()*0


def soft_regret_loss(prediction, target, family, candidate, scales,
                     temperature=.20):
    rows = []
    signs = prediction.new_tensor([1., -1., -1.])
    for fid in family.unique():
        mask = family == fid
        ids = candidate[mask].unique()
        p = torch.stack([prediction[mask & (candidate == c)].mean(0) for c in ids])
        y = torch.stack([target[mask & (candidate == c)].mean(0) for c in ids])
        utility = signs*p/scales
        probability = (utility/float(temperature)).softmax(0)
        expected = (probability*y).sum(0)
        regret = torch.stack([y[:, 0].max()-expected[0],
                              expected[1]-y[:, 1].min(),
                              expected[2]-y[:, 2].min()])/scales
        rows.append(regret.clamp_min(0).mean())
    return torch.stack(rows).mean()


def listwise_utility_loss(prediction, target, family, candidate, scales,
                          temperature=.50):
    rows = []
    signs = prediction.new_tensor([1., -1., -1.])
    for fid in family.unique():
        mask = family == fid
        ids = candidate[mask].unique()
        if len(ids) < 2:
            raise ValueError("listwise batches require complete candidate families")
        p = torch.stack([prediction[mask & (candidate == cid)].mean(0)
                         for cid in ids])
        y = torch.stack([target[mask & (candidate == cid)].mean(0)
                         for cid in ids])
        predicted_log_probability = ((signs*p/scales)/float(temperature)
                                     ).log_softmax(0)
        target_probability = ((signs*y/scales)/float(temperature)).softmax(0)
        rows.append(-(target_probability.detach()*predicted_log_probability
                      ).sum(0).mean())
    return torch.stack(rows).mean()


def fatigue_priority_effect_loss(prediction, target, family, candidate, scales,
                                 initial_fatigue, *, center=.55,
                                 temperature=.08):
    rows, priorities = [], []
    outcome_weight = prediction.new_tensor([1., 2., 2.])
    row_priority = 1. + 2.*torch.sigmoid(
        (initial_fatigue.detach().mean((1, 2))-float(center))/float(temperature))
    for fid in family.unique():
        mask = family == fid
        ids = candidate[mask].unique()
        if len(ids) < 2:
            raise ValueError("fatigue-priority effect batches require complete families")
        p = torch.stack([prediction[mask & (candidate == cid)].mean(0)
                         for cid in ids])
        y = torch.stack([target[mask & (candidate == cid)].mean(0)
                         for cid in ids])
        error = ((p-p.mean(0))-(y-y.mean(0)))/scales
        value = F.huber_loss(
            error, torch.zeros_like(error), delta=1., reduction="none")
        rows.append((value*outcome_weight).mean())
        priorities.append(row_priority[mask].mean())
    priority = torch.stack(priorities)
    return (torch.stack(rows)*priority).sum()/priority.sum()


def point_loss(prediction, inputs, labels, metadata, reference, *, use_effect=True,
               use_phase_supervision=True, loss_weights=None, effect_target=None):
    weights = dict(POINT_LOSS_WEIGHTS)
    weights.update(loss_weights or {})
    terms = {}
    for name, (field, channels) in CONTINUOUS.items():
        scale = prediction[name+"_mean"].new_tensor(reference["scales"][name])
        error = ((prediction[name+"_mean"]-labels[field][..., channels])/scale).square()
        terms[name] = error.mean()
        if name == "operation_progress":
            current = inputs["operation_history"][:, -1, :, :4].argmax(-1)
            mask = ((current == 1) | (current == 2))[:, None, :, None].expand_as(error)
            if mask.any():
                terms["operation_active"] = error[mask].mean()
            relevant = ((current == 1) | (current == 2)
                        | (inputs["plan_operation_dispatch"].amax(1) > 0))
            relevant = relevant | torch.cat(
                [torch.zeros_like(relevant[:, :1]), relevant[:, :-1]], -1)
            relevant = relevant[:, None, :, None].expand_as(error)
            if relevant.any():
                terms["operation_plan_relevant"] = error[relevant].mean()
        if name == "machine_elapsed":
            positive = labels[field][..., channels] > 0
            if positive.any():
                terms["machine_positive_elapsed"] = F.huber_loss(
                    prediction["machine_elapsed_positive_mean"][positive]/scale,
                    labels[field][..., channels][positive]/scale,
                    delta=1.0,
                )
            probability = prediction["machine_tick_positive_probability"].clamp(1e-6, 1-1e-6)
            terms["machine_tick_occurrence"] = F.binary_cross_entropy(
                probability, positive.to(probability.dtype))
    for name, (field, channels) in CATEGORICAL.items():
        logits = prediction[name+"_logits"]
        target = labels[field][..., channels]
        terms[name] = -(target*logits.log_softmax(-1)).sum(-1).mean()
    if use_phase_supervision and "latent_phase_probability" in prediction:
        terminal = prediction["latent_phase_probability"][..., -1].clamp(1e-6, 1-1e-6)
        completed = labels["future_operation"][..., 3]
        terms["phase_done"] = F.binary_cross_entropy(terminal, completed)
    if "latent_terminal_transition_probability" in prediction:
        probability = prediction["latent_terminal_transition_probability"][..., 0].clamp(
            1e-6, 1-1e-6)
        completed = labels["future_operation"][..., 3]
        current_completed = inputs["operation_history"][:, -1, :, 3]
        previous = torch.cat([current_completed[:, None], completed[:, :-1]], 1)
        event = completed*(1-previous)
        positive, negative = event > .5, event <= .5
        event_loss = probability.sum()*0
        if positive.any():
            event_loss = event_loss + .5*F.binary_cross_entropy(
                probability[positive], event[positive])
        if negative.any():
            event_loss = event_loss + (.5 if positive.any() else 1.)*F.binary_cross_entropy(
                probability[negative], event[negative])
        terms["event_clock_completion"] = event_loss
    groups = {k: torch.stack([v for n, v in terms.items() if n.startswith(k+"_")]).mean()
              for k in ("human", "agv", "machine", "gantry", "operation")}
    p, y = consequences(prediction, inputs), target_consequences(labels, inputs)
    normalized_outcome = (p-y)/p.new_tensor(reference["outcome_scales"])
    absolute = F.huber_loss(normalized_outcome, torch.zeros_like(normalized_outcome), delta=1.0)
    fatigue_scale = p.new_tensor(reference["scales"]["human_bounded"][1])
    fatigue_error = ((prediction["human_bounded_mean"][..., 1]
                     - labels["future_human"][..., 15])/fatigue_scale)
    fatigue_priority = 1. + 2.*torch.sigmoid(
        (prediction["initial_fatigue"].detach().mean((1, 2))-.55)/.08)
    fatigue_endpoint = (F.huber_loss(
        fatigue_error, torch.zeros_like(fatigue_error), delta=1.,
        reduction="none").mean((1, 2))*fatigue_priority).sum(
        )/fatigue_priority.sum()
    scales = p.new_tensor(reference["effect_scales"])
    if use_effect:
        y_effect = y if effect_target is None else effect_target.to(y.dtype)
        decision = decision_consequences(
            prediction, inputs, metadata["family_id"], detach_dynamics=True)
        effect = effect_loss(decision, y_effect, metadata["family_id"], metadata["candidate_id"], scales)
        centered = centered_effect_loss(
            decision, y_effect, metadata["family_id"], metadata["candidate_id"], scales)
        ranking = ranking_loss(
            decision, y_effect, metadata["family_id"], metadata["candidate_id"], scales)
        listwise = listwise_utility_loss(
            decision, y_effect, metadata["family_id"], metadata["candidate_id"], scales)
        regret = soft_regret_loss(
            decision, y_effect, metadata["family_id"], metadata["candidate_id"], scales)
        direct = prediction.get("direct_effect_score", torch.zeros_like(p))
        residual_target = y_effect-p.detach()
        residual = processing_priority_centered_effect_loss(
            direct, residual_target, inputs, metadata["family_id"],
            metadata["candidate_id"], scales,
            upweight=weights["processing_effect_upweight"])
        high_fatigue = fatigue_priority_effect_loss(
            decision, y_effect, metadata["family_id"], metadata["candidate_id"],
            scales, prediction["initial_fatigue"])
    else:
        effect = centered = ranking = listwise = regret = residual = high_fatigue = p.sum()*0
    phase_residual = prediction.get("latent_phase_progress_residual")
    phase_regularization = (phase_residual.square().mean()
                            if phase_residual is not None else p.sum()*0)
    resource_residual = prediction.get("latent_resource_progress_residual")
    resource_regularization = (resource_residual.square().mean()
                               if resource_residual is not None else p.sum()*0)
    direct_score = prediction.get("direct_effect_score")
    direct_regularization = ((direct_score/scales).square().mean()
                             if direct_score is not None else p.sum()*0)
    terms.update({"absolute_consequence": absolute,
                  "fatigue_endpoint": fatigue_endpoint,
                  "high_fatigue_effect": high_fatigue,
                  "effect_magnitude": effect,
                  "effect_centered": centered, "effect_ranking": ranking,
                  "effect_listwise": listwise,
                  "effect_residual": residual, "soft_regret": regret,
                  "phase_residual_regularization": phase_regularization,
                  "resource_residual_regularization": resource_regularization,
                  "direct_effect_regularization": direct_regularization})
    state = torch.stack(list(groups.values())).mean()
    loss = (weights["state"]*state
            + weights["absolute_consequence"]*absolute
            + weights["effect_magnitude"]*effect
            + weights["effect_centered"]*centered
            + weights["effect_ranking"]*ranking
            + weights["effect_listwise"]*listwise
            + weights["effect_residual"]*residual
            + weights["soft_regret"]*regret
            + weights["fatigue_endpoint"]*fatigue_endpoint
            + weights["high_fatigue_effect"]*high_fatigue
            + weights["phase_done"]*terms.get("phase_done", state*0)
            + weights["event_clock_completion"]*terms.get(
                "event_clock_completion", state*0)
            + weights["phase_residual_regularization"]*phase_regularization
            + weights["resource_residual_regularization"]*resource_regularization
            + weights["direct_effect_regularization"]*direct_regularization)
    terms.update({"state_group_mean": state,
                  **{f"group_{k}": v for k, v in groups.items()}})
    return loss, terms
