"""Stochastic rollout module and its training objectives (energy score and replication anchor)."""
from __future__ import annotations

import math
import torch
from torch import nn


NOISE_ENTITY = {
    "initial_fatigue": "human",
    "accumulation": "human",
    "recovery": "human",
    "human_service": "human",
    "auto_agv": "agv",
    "auto_machine": "machine",
    "auto_gantry": "gantry",
    "completion": "operation",
    "typed_fatigue": "human",
    "typed_intensity": "human",
    "typed_efficiency": "human",
    "typed_progress": "operation",
}
NOISE_MAX_SCALE = {
    "initial_fatigue": 0.75,
    "accumulation": 1.0,
    "recovery": 1.0,
    "human_service": 1.0,
    "auto_agv": 1.0,
    "auto_machine": 1.0,
    "auto_gantry": 1.0,
    "completion": 2.0,
    "typed_fatigue": 0.5,
    "typed_intensity": 1.5,
    "typed_efficiency": 1.5,
    "typed_progress": 1.5,
}

COUPLED_NOISE = ("initial_fatigue", "accumulation", "recovery", "human_service",
                 "auto_agv", "auto_machine", "auto_gantry", "completion")
TYPED_NOISE = ("initial_fatigue", "typed_fatigue", "typed_intensity",
               "typed_efficiency", "typed_progress")
PHYSIOLOGY_NOISE = {"initial_fatigue", "accumulation", "recovery",
                    "typed_fatigue", "typed_intensity", "typed_efficiency"}

PARAMETER_PRIOR = {"param_accumulation": .25, "param_recovery": .25,
                   "param_threshold": .05, "param_sensitivity": .15}

DEFAULT_FORWARD_BATCH_LIMIT = 512


def _repeat_inputs(inputs, samples):
    return {k: v.unsqueeze(0).expand(samples, *v.shape).reshape(samples*v.shape[0], *v.shape[1:])
            for k, v in inputs.items()}


def _retained_output(output):
    return {k: v for k, v in output.items()
            if k.endswith("_mean") or k.endswith("_logits") or k in {
                "initial_fatigue", "operation_lower_bound", "machine_tick_positive_probability",
                "latent_human_commitment", "latent_agv_commitment",
                "latent_machine_commitment", "latent_gantry_commitment",
                "latent_release_probability", "latent_release_event", "latent_role_weights",
            }}


def _reshape_output(output, samples, batch):
    return {k: v.reshape(samples, batch, *v.shape[1:]) for k, v in _retained_output(output).items()}


class JointTrajectoryProbe(nn.Module):
    """Stochastic rollout module: learned process-noise scales, event sampling and PLUP parameter perturbations.

    Each draw reruns the deterministic dynamics with sampled noise, so uncertainty propagates jointly through
    fatigue, efficiency, resources and progress. ``parameter_prior`` holds the worker-level SDs of PLUP and the
    ``crew`` argument of ``sample`` the crew-level posterior (grid points, probabilities) of one decision state.
    """

    def __init__(self, width, variant="coupled"):
        super().__init__()
        self.variant = variant
        self.noise_names = COUPLED_NOISE if variant.startswith("coupled") else TYPED_NOISE
        self.scale_heads = nn.ModuleDict({name: nn.Linear(width, 1) for name in self.noise_names})
        self.global_scale = nn.ParameterDict({name: nn.Parameter(torch.full((1,), -3.0)) for name in self.noise_names})
        self.shared_logit = nn.ParameterDict({name: nn.Parameter(torch.zeros(1)) for name in self.noise_names})
        self.event_logit_temperature = nn.Parameter(torch.zeros(1))
        self.parameter_prior = None
        for head in self.scale_heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def event_probability_temperature(self):
        return self.event_logit_temperature.exp().clamp(.1, 2.)

    def scales(self, deterministic):
        result = {}
        for name in self.noise_names:
            entity = NOISE_ENTITY[name]
            feature = deterministic[entity+"_features"].detach()
            if name == "initial_fatigue":
                feature = feature[:, 0]
            raw = self.global_scale[name] + self.scale_heads[name](feature)
            result[name] = NOISE_MAX_SCALE[name]*torch.sigmoid(raw)
        return result

    def shared_fraction(self):
        return {name: torch.sigmoid(value).clamp(.01, .99) for name, value in self.shared_logit.items()}

    @staticmethod
    def _draw_standard(shape, *, generator, device, dtype, group_index=None):
        if group_index is None:
            return torch.randn(shape, generator=generator, device=device, dtype=dtype)
        groups = int(group_index.max().item())+1
        grouped = torch.randn((shape[0], groups, *shape[2:]), generator=generator, device=device, dtype=dtype)
        return grouped[:, group_index]

    def draw_noise(self, deterministic, samples, *, generator, group_index=None):
        scales, fractions = self.scales(deterministic), self.shared_fraction()
        result = {}
        for name, scale in scales.items():
            shape = (samples, *scale.shape)
            local = self._draw_standard(shape, generator=generator, device=scale.device,
                                        dtype=scale.dtype, group_index=group_index)
            shared_shape = (samples, scale.shape[0], *([1]*(scale.ndim-1)))
            shared = self._draw_standard(shared_shape, generator=generator, device=scale.device,
                                         dtype=scale.dtype, group_index=group_index)
            rho = fractions[name]
            epsilon = rho.sqrt()*shared + (1-rho).sqrt()*local
            result[name] = epsilon*scale.unsqueeze(0)
        return result

    @staticmethod
    def draw_event_uniform(reference, samples, *, generator, group_index=None):
        shape = (samples, *reference.shape)
        if group_index is None:
            return torch.rand(shape, generator=generator, device=reference.device, dtype=reference.dtype)
        groups = int(group_index.max().item())+1
        grouped = torch.rand((samples, groups, *reference.shape[1:]), generator=generator,
                             device=reference.device, dtype=reference.dtype)
        return grouped[:, group_index]

    def sample(self, model, inputs, deterministic, samples, *, seed, group_index=None,
               hard_events=False, event_temperature=.35, noise_multiplier=1.,
               physiology_noise_multiplier=None, progress_noise_multiplier=None,
               event_probability_temperature=1.,
               forward_batch_limit=DEFAULT_FORWARD_BATCH_LIMIT, crew=None):
        generator = torch.Generator(device=next(model.parameters()).device)
        generator.manual_seed(int(seed))
        noise = self.draw_noise(deterministic, samples, generator=generator, group_index=group_index)
        if physiology_noise_multiplier is None:
            physiology_noise_multiplier = noise_multiplier
        if progress_noise_multiplier is None:
            progress_noise_multiplier = noise_multiplier
        noise = {k: v*float(physiology_noise_multiplier if k in PHYSIOLOGY_NOISE
                            else progress_noise_multiplier) for k, v in noise.items()}
        if self.variant.startswith("coupled"):
            noise["release_uniform"] = self.draw_event_uniform(
                deterministic["latent_release_probability"], samples,
                generator=generator, group_index=group_index)
        if self.variant.startswith("coupled") and self.parameter_prior:
            reference = deterministic["initial_fatigue"]
            for name, sd in self.parameter_prior.items():
                standard = torch.randn((samples, 1, *reference.shape[1:]), generator=generator,
                                       device=reference.device, dtype=reference.dtype)
                noise[name] = (float(sd)*standard).expand(samples, *reference.shape)
            if crew is not None:
                points, prob = (torch.as_tensor(v, device=reference.device, dtype=reference.dtype) for v in crew)
                index = torch.multinomial(prob, samples, replacement=True, generator=generator)
                cell = float(points[1, 1]-points[0, 1]) if points.shape[0] > 1 else 0.
                jitter = (torch.rand((samples, 2), generator=generator, device=reference.device,
                                     dtype=reference.dtype)-.5)*cell
                theta = points[index] + jitter
                for k, name in enumerate(("param_accumulation", "param_recovery")):
                    noise[name] = noise[name] + theta[:, k].reshape(samples, *([1]*reference.ndim))
        batch = next(iter(inputs.values())).shape[0]
        flattened = {k: v.reshape(samples*batch, *v.shape[2:]) for k, v in noise.items()}
        total = samples*batch
        if forward_batch_limit is None:
            forward_batch_limit = total
        if not isinstance(forward_batch_limit, int) or forward_batch_limit < 1:
            raise ValueError("forward_batch_limit must be a positive integer or None")
        event_mode = "hard" if hard_events else "relaxed"
        effective_probability_temperature = (
            self.event_probability_temperature()*float(event_probability_temperature))
        if total <= forward_batch_limit:
            output = model(
                _repeat_inputs(inputs, samples), process_noise=flattened,
                event_mode=event_mode, event_temperature=event_temperature,
                event_probability_temperature=effective_probability_temperature)
        else:
            collected = {}
            for start in range(0, total, forward_batch_limit):
                stop = min(start+forward_batch_limit, total)
                row = torch.arange(start, stop, device=next(iter(inputs.values())).device)
                row = torch.remainder(row, batch)
                repeated_chunk = {k: v.index_select(0, row) for k, v in inputs.items()}
                noise_chunk = {k: v[start:stop] for k, v in flattened.items()}
                chunk = _retained_output(model(
                    repeated_chunk, process_noise=noise_chunk,
                    event_mode=event_mode, event_temperature=event_temperature,
                    event_probability_temperature=effective_probability_temperature))
                for name, value in chunk.items():
                    collected.setdefault(name, []).append(value)
            output = {name: torch.cat(values, 0)
                      for name, values in collected.items()}
        return _reshape_output(output, samples, batch)


def _masked_mse(error, mask=None):
    if mask is None:
        return error.square().mean(tuple(range(2, error.ndim)))
    while mask.ndim < error.ndim:
        mask = mask.unsqueeze(0)
    mask = mask.expand_as(error)
    numerator = (error.square()*mask).sum(tuple(range(2, error.ndim)))
    denominator = mask.sum(tuple(range(2, error.ndim))).clamp_min(1)
    return numerator/denominator


def trajectory_distance(left, right, inputs, reference):
    if left["human_bounded_mean"].ndim == right["human_bounded_mean"].ndim:
        right_human = right["human_bounded_mean"]
        right_progress = right["operation_progress_mean"]
    else:
        right_human = right["human_bounded_mean"].unsqueeze(0)
        right_progress = right["operation_progress_mean"].unsqueeze(0)
    human_scale = left["human_bounded_mean"].new_tensor(reference["scales"]["human_bounded"])
    operation_scale = float(reference["scales"]["operation_progress"][0])
    human_error = (left["human_bounded_mean"]-right_human)/human_scale
    intensity = _masked_mse(human_error[..., 0:1])
    fatigue = _masked_mse(human_error[..., 1:2])
    efficiency = _masked_mse(human_error[..., 2:3])
    current = inputs["operation_history"][:, -1, :, :4].argmax(-1)
    relevant = ((current == 1) | (current == 2) |
                (inputs["plan_operation_dispatch"].amax(1) > 0))
    relevant = relevant | torch.cat([torch.zeros_like(relevant[:, :1]), relevant[:, :-1]], -1)
    active = relevant[:, None, :, None]
    progress_error = (left["operation_progress_mean"]-right_progress)/operation_scale
    progress = _masked_mse(progress_error, active)
    return torch.sqrt(intensity+fatigue+efficiency+progress+1e-8)


def _outcome_distance(left, right, scales):
    error = (left-right)/left.new_tensor(scales)
    return torch.sqrt(error.square().mean(-1)+1e-8)


def energy_score_loss(samples, labels, inputs, reference, outcome_weight=.5):
    truth = {"human_bounded_mean": labels["future_human"][..., 14:17],
             "operation_progress_mean": labels["future_operation"][..., 4:5]}
    first = trajectory_distance(samples, truth, inputs, reference).mean()
    if samples["human_bounded_mean"].shape[0] < 2:
        raise ValueError("energy score needs at least two draws")
    paired_left = {k: v[0::2] for k, v in samples.items()}
    paired_right = {k: v[1::2] for k, v in samples.items()}
    second = trajectory_distance(paired_left, paired_right, inputs, reference).mean()
    state_score = first-.5*second
    sample_outcomes = consequence_samples(samples, inputs)
    truth_outcomes = consequence_samples({
        "human_bounded_mean": truth["human_bounded_mean"].unsqueeze(0),
        "operation_progress_mean": truth["operation_progress_mean"].unsqueeze(0),
    }, inputs).squeeze(0)
    outcome_first = _outcome_distance(sample_outcomes, truth_outcomes.unsqueeze(0),
                                      reference["outcome_scales"]).mean()
    outcome_second = _outcome_distance(sample_outcomes[0::2], sample_outcomes[1::2],
                                       reference["outcome_scales"]).mean()
    return state_score + float(outcome_weight)*(outcome_first-.5*outcome_second)


def paired_replication_scale_loss(samples, labels, inputs, metadata, reference,
                                  pooled_shrinkage=0.5, full_replication_std=None,
                                  precise=None, pooling="rms"):
    sampled = consequence_samples(samples, inputs)
    truth = consequence_samples({
        "human_bounded_mean": labels["future_human"][..., 14:17].unsqueeze(0),
        "operation_progress_mean": labels["future_operation"][..., 4:5].unsqueeze(0),
    }, inputs).squeeze(0)
    family, candidate = metadata["family_id"], metadata["candidate_id"]
    scale = sampled.new_tensor(reference["outcome_scales"])
    floor = .01*scale
    pair_empirical, pair_predicted, pair_precise = [], [], []
    for fid in family.unique():
        for cid in candidate[family == fid].unique():
            index = torch.nonzero((family == fid) & (candidate == cid), as_tuple=False).flatten()
            if len(index) != 2:
                raise ValueError("paired replication scale loss requires exactly two replications")
            exact = precise is not None and bool(precise[index[0]])
            pair_empirical.append(full_replication_std[index[0]].to(truth.dtype) if exact
                                  else (truth[index[0]]-truth[index[1]]).abs()/math.sqrt(2.))
            pair_precise.append(exact)
            pair_predicted.append(sampled[:, index].std(0, unbiased=True).mean(0))
    pair_empirical = torch.stack(pair_empirical)
    if pooling == "log":
        log_sd = torch.log(pair_empirical+floor)
        shrunk_empirical = torch.exp(pooled_shrinkage*log_sd.mean(0, keepdim=True)
                                     + (1-pooled_shrinkage)*log_sd)-floor
    elif pooling == "rms":
        pooled_variance = pair_empirical.square().mean(0, keepdim=True)
        shrunk_empirical = torch.sqrt(
            pooled_shrinkage*pooled_variance
            + (1-pooled_shrinkage)*pair_empirical.square())
    else:
        raise ValueError(f"unknown anchor pooling {pooling!r}")
    exact_rows = torch.as_tensor(pair_precise, device=pair_empirical.device)[:, None]
    shrunk_empirical = torch.where(exact_rows, pair_empirical, shrunk_empirical)
    rows = []
    for empirical, predicted in zip(shrunk_empirical, pair_predicted):
        log_ratio = torch.log((predicted+floor)/(empirical+floor))
        rows.append(torch.nn.functional.huber_loss(
            log_ratio, torch.zeros_like(log_ratio), delta=1.0))
    return torch.stack(rows).mean()


def consequence_samples(samples, inputs):
    fatigue = samples["human_bounded_mean"][..., 1]
    initial_progress = inputs["operation_history"][:, -1, :, 4].sum(-1)
    progress = samples["operation_progress_mean"][:, :, -1, :, 0].sum(-1)-initial_progress[None]
    return torch.stack([progress, fatigue.mean((-1, -2)), fatigue.amax((-1, -2))], -1)
