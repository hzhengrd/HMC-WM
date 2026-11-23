"""HMC-WM point model: schedule-conditioned relational backbone, mechanism layer, RN-FEC and candidate-effect head.

The forward pass reads only deployment inputs. A candidate schedule rewires the commitment matrices of workers, AGVs,
machines and gantries slot by slot; worker fatigue follows exposure-driven accumulation and recovery, operations move
through semi-Markov phases, and the efficiency fed back to service rates is reference-normalized at the decision
point (RN-FEC). ``variant`` selects the ablations reported in the paper.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .contract import INPUT_KEYS
from .layers import MLP, TemporalEntityEncoder, resource_adjacency

VARIANTS = (
    "typed_no_plan",
    "typed_no_effect",
    "typed",
    "coupled_no_relational_effect",
    "coupled_no_resource",
    "coupled_no_phase",
    "coupled_no_feedback",
    "coupled",
)
FEEDBACK_ABSOLUTE_EXPONENT = .1
HUMAN_OPERATION_CHANNELS = tuple(range(14)) + tuple(range(16, 23))
if 14 in HUMAN_OPERATION_CHANNELS or 15 in HUMAN_OPERATION_CHANNELS:
    raise RuntimeError("fatigue proxy leaked into the operational encoder")
ENTITIES = {"human": (5, len(HUMAN_OPERATION_CHANNELS)), "agv": (2, 9), "machine": (7, 5),
            "gantry": (2, 7), "operation": (60, 5)}
PHASES = ("prepare", "automatic", "resource_wait", "handoff", "done")
PREPARE, AUTOMATIC, RESOURCE_WAIT, HANDOFF, DONE = range(len(PHASES))
MECHANISM_TRACE_DIM = 23
CATEGORIES = {"human_physical": 5, "human_allocation": 4, "human_navigation": 3,
              "agv_mode": 3, "agv_navigation": 3, "machine_status": 4,
              "gantry_status": 4, "operation_status": 4}
CONT_DIMS = {"human_position": 2, "human_bounded": 3, "agv_position": 2,
             "agv_route": 1, "machine_elapsed": 1, "gantry_position": 2,
             "operation_progress": 1}


def fatigue_step(fatigue, accumulation, recovery):
    """Exact one-slot solution of dF/dt = a(1 - F) - rF."""
    rate = accumulation + recovery
    decay = torch.exp(-rate)
    gain = -torch.expm1(-rate) / rate.clamp_min(1e-12)
    return fatigue * decay + accumulation * gain


def efficiency(fatigue, threshold, sensitivity, minimum=0.):
    residual = torch.exp(-sensitivity * F.relu(fatigue - threshold))
    return torch.maximum(torch.as_tensor(minimum, dtype=residual.dtype,
                                         device=residual.device), residual)


def expected_efficiency(fatigue, threshold, sensitivity, minimum, sigma):
    """E[max(minimum, exp(-sensitivity * relu(X)))] for X ~ N(fatigue - threshold, sigma^2)."""
    ndtr = torch.special.ndtr
    mu, s = fatigue - threshold, sensitivity
    sigma = sigma.clamp_min(1e-3)
    floor_excess = -torch.log(minimum.clamp_min(1e-4))/s
    below = ndtr(-mu/sigma)
    middle = torch.exp(-s*mu + .5*(s*sigma)**2)*(
        ndtr((floor_excess - mu + s*sigma**2)/sigma) - ndtr((-mu + s*sigma**2)/sigma))
    at_floor = minimum*(1 - ndtr((floor_excess - mu)/sigma))
    return (below + middle + at_floor).clamp(0., 1.)


def commit(previous, action, operation):
    """Update agent-operation commitments: action 2 assigns, action 3 releases, other actions keep the commitment."""
    specified = (action == 2) & (operation >= 0)
    proposed = F.one_hot(operation.clamp_min(0), 60).to(previous.dtype)
    updated = torch.where(specified[..., None], proposed, previous)
    recovery = action == 3
    return torch.where(recovery[..., None], torch.zeros_like(updated), updated)


def resource_commit(previous, adjacency, dispatch):
    """Allocate the remaining capacity of each resource over the eligible requested operations."""
    remaining = (1 - previous.sum(-1, keepdim=True)).clamp(0, 1)
    request = adjacency[None] * dispatch[:, None]
    request = request / request.sum(-1, keepdim=True).clamp_min(1)
    return previous + remaining * request


def advance_phase(phase, hazard):
    """Move expected phase mass forward by one phase; the terminal phase is absorbing."""
    if phase.shape != hazard.shape or phase.shape[-1] != len(PHASES):
        raise ValueError("phase and hazard must have matching [...,5] shapes")
    moving = phase * hazard.clamp(0, 1)
    staying = phase - moving
    shifted = torch.cat([torch.zeros_like(moving[..., :1]), moving[..., :-1]], -1)
    shifted[..., DONE] = shifted[..., DONE] + moving[..., DONE]
    return staying + shifted


class HMCWM(nn.Module):
    def __init__(self, d_model=64, variant="coupled", proxy_mean=0., proxy_scale=1.,
                 position_stats=None, effect_scales=None):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant, self.d_model = variant, d_model
        self.coupled = variant.startswith("coupled")
        self.use_plan = variant != "typed_no_plan"
        self.use_resource_events = variant != "coupled_no_resource"
        self.use_phase_dynamics = variant != "coupled_no_phase"
        self.use_direct_effect = variant not in {
            "typed_no_plan", "typed_no_effect", "coupled_no_relational_effect"}
        self.encoders = nn.ModuleDict({k: TemporalEntityEncoder(c, n, d_model, 0.)
                                       for k, (n, c) in ENTITIES.items()})
        self.updates = nn.ModuleDict({k: nn.GRUCell(d_model, d_model) for k in ENTITIES})
        self.messages = nn.ModuleDict({k: MLP(4*d_model, d_model, 2*d_model, 0.) for k in ENTITIES})
        self.time = nn.Embedding(6, d_model)
        self.haction = nn.Embedding(4, d_model)
        self.aaction = nn.Embedding(3, d_model)
        self.dispatch = nn.Linear(1, d_model)
        self.defer = nn.Linear(1, d_model)
        self.capacity = nn.Linear(1, d_model)
        self.initial_encoder = TemporalEntityEncoder(2, 5, d_model, 0.)
        self.initial_delta = nn.Linear(d_model, 1)
        nn.init.zeros_(self.initial_delta.weight)
        nn.init.zeros_(self.initial_delta.bias)
        self.initial_progress_delta = nn.Linear(d_model, 1)
        nn.init.zeros_(self.initial_progress_delta.weight)
        nn.init.zeros_(self.initial_progress_delta.bias)
        self.fatigue_context = nn.Linear(1, d_model)
        self.cat_heads = nn.ModuleDict({k: nn.Linear(d_model, n) for k, n in CATEGORIES.items()})
        self.point_heads = nn.ModuleDict({k: nn.Linear(d_model, n) for k, n in CONT_DIMS.items()})
        nn.init.constant_(self.point_heads["operation_progress"].bias, -5.)
        self.occupancy = nn.Linear(d_model, 5)
        self.mode_load = nn.Linear(d_model, 5)
        self.busy_exposure = nn.Linear(d_model, 1)
        nn.init.zeros_(self.busy_exposure.weight)
        nn.init.constant_(self.busy_exposure.bias, -2.)
        self.productive_fraction = nn.Linear(d_model, 5)
        self.rates = nn.Linear(d_model, 2)
        self.eta_global = nn.Parameter(torch.tensor([0., -.56, 0.]))
        self.eta_context = nn.Linear(d_model, 3)
        nn.init.zeros_(self.eta_context.weight)
        nn.init.zeros_(self.eta_context.bias)
        self.eta_uncertainty = nn.Linear(d_model, 1)
        nn.init.zeros_(self.eta_uncertainty.weight)
        nn.init.constant_(self.eta_uncertainty.bias, math.log(math.expm1(.28)))
        self.duration_quantization = nn.Linear(d_model, 1)
        self.service = nn.Linear(d_model, 1)
        self.auto_phase = nn.Linear(d_model, 1)
        self.role_gate = nn.Linear(d_model, 4)
        self.role_bottleneck = nn.Linear(d_model, 1)
        self.role_scale = nn.Linear(d_model, 1)
        self.phase_residual = nn.Linear(2*d_model + len(PHASES), len(PHASES))
        self.phase_hazard = nn.Linear(d_model, len(PHASES)-1)
        self.phase_service_scale = nn.Linear(d_model, len(PHASES)-1)
        self.wait_release = nn.Linear(d_model, 1)
        self.phase_progress_residual = MLP(
            d_model + 2*len(PHASES) + 4, 1, 2*d_model, 0.)
        nn.init.zeros_(self.phase_progress_residual.net[-1].weight)
        nn.init.zeros_(self.phase_progress_residual.net[-1].bias)
        self.generic_operation_service = MLP(d_model, 1, 2*d_model, 0.)
        self.resource_progress_residual = MLP(
            d_model + 8, 1, 2*d_model, 0.)
        nn.init.zeros_(self.resource_progress_residual.net[-1].weight)
        nn.init.zeros_(self.resource_progress_residual.net[-1].bias)
        self.work_map = nn.Linear(d_model, 1)
        self.completion = nn.Linear(d_model, 1)
        self.bundled_handoff = nn.Linear(d_model, 1)
        self.tick_occurrence = nn.Linear(d_model, 1)
        self.state_feedback = nn.Linear(5, d_model)
        self.effect_human = nn.Linear(len(HUMAN_OPERATION_CHANNELS)+1, d_model)
        self.effect_agv = nn.Linear(9, d_model)
        self.effect_machine = nn.Linear(5, d_model)
        self.effect_gantry = nn.Linear(7, d_model)
        self.effect_operation = nn.Linear(5, d_model)
        self.effect_human_id = nn.Embedding(5, d_model)
        self.effect_agv_id = nn.Embedding(2, d_model)
        self.effect_machine_id = nn.Embedding(7, d_model)
        self.effect_gantry_id = nn.Embedding(2, d_model)
        self.effect_operation_id = nn.Embedding(60, d_model)
        self.effect_slot = nn.Embedding(6, d_model)
        self.effect_human_action = nn.Embedding(4, d_model)
        self.effect_agv_action = nn.Embedding(3, d_model)
        self.effect_dispatch = nn.Linear(1, d_model, bias=False)
        self.effect_defer = nn.Linear(1, d_model)
        effect_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=2*d_model,
            dropout=.05, activation="gelu", batch_first=True, norm_first=True)
        self.effect_relations = nn.TransformerEncoder(effect_layer, num_layers=2)
        self.effect_mechanism = MLP(
            MECHANISM_TRACE_DIM, d_model, 2*d_model, .05)
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=2*d_model,
            dropout=.05, activation="gelu", batch_first=True, norm_first=True)
        self.effect_temporal = nn.TransformerEncoder(temporal_layer, num_layers=1)
        self.effect_fusion = MLP(2*d_model, d_model, 2*d_model, .05)
        self.effect_head = nn.Linear(d_model, 3)
        self.effect_gate_logits = nn.Parameter(torch.full((3,), -2.0))
        nn.init.zeros_(self.effect_head.weight)
        nn.init.zeros_(self.effect_head.bias)
        subtask_phase = torch.tensor([
            [1., 0., 0., 0., 0.],
            [0., 0., 0., 1., 0.],
            [0., .5, 0., .5, 0.],
            [1., 0., 0., 0., 0.],
            [0., 1., 0., 0., 0.],
            [0., 0., 0., 1., 0.],
            [1., 0., 0., 0., 0.],
            [1., 0., 0., 0., 0.],
            [0., 0., 1., 0., 0.],
        ])
        self.register_buffer("subtask_phase", subtask_phase)
        machine, gantry = resource_adjacency()
        self.register_buffer("machine_adjacency", machine)
        self.register_buffer("gantry_adjacency", gantry)
        self.register_buffer("phase_gantry_adjacency", torch.ones_like(gantry))
        self.register_buffer("proxy_mean", torch.tensor(float(proxy_mean)))
        self.register_buffer("proxy_scale", torch.tensor(float(proxy_scale)))
        self.register_buffer("effect_scales", torch.tensor(
            [0.01, .001, .001] if effect_scales is None else effect_scales,
            dtype=torch.float32))
        for name in ("human", "agv", "gantry"):
            stats = (position_stats or {}).get(name, {"mean": [0., 0.], "scale": [1., 1.]})
            self.register_buffer(name+"_pos_mean", torch.tensor(stats["mean"]))
            self.register_buffer(name+"_pos_scale", torch.tensor(stats["scale"]))

    def initial_fatigue(self, inputs):
        observation = inputs["human_observation"]
        valid = observation[..., 15] > .5
        proxy = torch.where(valid, observation[..., 14], 0.)
        history = torch.stack([proxy, valid.to(proxy.dtype)], -1)
        latent = self.initial_encoder(history)
        indices = torch.arange(6, device=proxy.device)[None, :, None]
        last = torch.where(valid, indices, -1).max(1).values
        latest = proxy.gather(1, last.clamp_min(0)[:, None]).squeeze(1)
        native = latest * self.proxy_scale + self.proxy_mean
        native = torch.where(last >= 0, native, torch.full_like(native, .5)).clamp(.0001, .9999)
        return torch.sigmoid(torch.logit(native)[..., None] + .5*self.initial_delta(latent))

    def candidate_effect_score(self, inputs, mechanism_trace=None):
        human_action = inputs["plan_human_action"]
        agv_action = inputs["plan_agv_action"]
        if not self.use_plan:
            human_action = torch.zeros_like(human_action)
            agv_action = torch.zeros_like(agv_action)
        dispatch = (inputs["plan_operation_dispatch"] if self.use_plan else
                    torch.zeros_like(inputs["plan_operation_dispatch"]))
        defer = (inputs["plan_defer"] if self.use_plan else
                 torch.zeros_like(inputs["plan_defer"]))
        batch = human_action.shape[0]
        if not self.use_direct_effect:
            return inputs["static_human_capacity"].new_zeros(batch, 3)
        device = human_action.device
        human_obs = inputs["human_observation"][:, -1, :,
                                                 list(HUMAN_OPERATION_CHANNELS)]
        human = self.effect_human(torch.cat([
            human_obs, inputs["static_human_capacity"][..., None]], -1))
        human = human + self.effect_human_id(torch.arange(5, device=device))[None]
        agv = (self.effect_agv(inputs["agv_history"][:, -1])
               + self.effect_agv_id(torch.arange(2, device=device))[None])
        machine = (self.effect_machine(inputs["machine_history"][:, -1])
                   + self.effect_machine_id(torch.arange(7, device=device))[None])
        gantry = (self.effect_gantry(inputs["gantry_history"][:, -1])
                  + self.effect_gantry_id(torch.arange(2, device=device))[None])
        operation = (self.effect_operation(inputs["operation_history"][:, -1])
                     + self.effect_operation_id(torch.arange(60, device=device))[None])

        slot = self.effect_slot(torch.arange(6, device=device))[None, :, None]
        human_message = human[:, None] + slot + self.effect_human_action(human_action)
        human_operation = inputs["plan_human_operation"]
        human_valid = ((human_operation >= 0) & (human_action == 2))
        if not self.use_plan:
            human_valid = torch.zeros_like(human_valid)
        human_edge = (F.one_hot(human_operation.clamp_min(0), 60).to(human.dtype)
                      * human_valid[..., None])
        human_to_operation = torch.einsum(
            "btho,bthd->bod", human_edge, human_message)

        agv_message = agv[:, None] + slot + self.effect_agv_action(agv_action)
        agv_operation = inputs["plan_agv_operation"]
        agv_valid = ((agv_operation >= 0) & (agv_action == 2))
        if not self.use_plan:
            agv_valid = torch.zeros_like(agv_valid)
        agv_edge = (F.one_hot(agv_operation.clamp_min(0), 60).to(agv.dtype)
                    * agv_valid[..., None])
        agv_to_operation = torch.einsum("btao,btad->bod", agv_edge, agv_message)

        slot_message = slot[:, :, 0].expand(batch, -1, -1)
        dispatch_to_operation = torch.einsum(
            "bto,btd->bod", dispatch, slot_message)
        dispatch_to_operation = dispatch_to_operation + self.effect_dispatch(
            dispatch.sum(1)[..., None])
        machine_to_operation = torch.einsum(
            "ro,brd->bod", self.machine_adjacency.to(machine.dtype), machine)
        gantry_to_operation = torch.einsum(
            "ro,brd->bod", self.phase_gantry_adjacency.to(gantry.dtype), gantry)
        relation_count = (human_edge.sum((1, 2)) + agv_edge.sum((1, 2))
                          + dispatch.sum(1)).clamp_min(1.)[..., None]
        structural = operation + ((human_to_operation + agv_to_operation
                                    + dispatch_to_operation) / relation_count)
        structural = structural + machine_to_operation + gantry_to_operation
        if mechanism_trace is None:
            mechanism_trace = structural.new_zeros(
                batch, 6, 60, MECHANISM_TRACE_DIM)
        if mechanism_trace.shape != (batch, 6, 60, MECHANISM_TRACE_DIM):
            raise ValueError(
                "mechanism trace must have shape [batch,6,60,23]")
        trajectory = self.effect_mechanism(mechanism_trace.detach())
        trajectory = trajectory + self.effect_slot(
            torch.arange(6, device=device))[None, :, None]
        trajectory = self.effect_temporal(
            trajectory.transpose(1, 2).reshape(batch*60, 6, self.d_model)
        ).reshape(batch, 60, 6, self.d_model).transpose(1, 2)
        slot_relevance = (dispatch + human_edge.sum(2) + agv_edge.sum(2))
        active = inputs["operation_history"][:, -1, :, 1:3].sum(-1)
        slot_relevance = slot_relevance + .10*active[:, None]
        trajectory_pool = (trajectory*slot_relevance[..., None]).sum(1)
        trajectory_pool = trajectory_pool / slot_relevance.sum(
            1, keepdim=False)[..., None].clamp_min(1e-6)
        tokens = self.effect_relations(
            self.effect_fusion(torch.cat([structural, trajectory_pool], -1)))
        relevance = (.10*active + human_edge.sum((1, 2))
                     + agv_edge.sum((1, 2)) + dispatch.sum(1)).clamp(max=8.)
        relevance = relevance + 1e-3
        operation_score = torch.tanh(self.effect_head(tokens))
        pooled_score = (operation_score*relevance[..., None]).sum(1)
        pooled_score = pooled_score/relevance.sum(1, keepdim=True).clamp_min(1e-6)
        gate = torch.sigmoid(self.effect_gate_logits)
        score = 2.*self.effect_scales*gate*pooled_score
        return score

    def effect_parameters(self):
        return [parameter for name, parameter in self.named_parameters()
                if name.startswith("effect_")]

    @staticmethod
    def _initial_assignment(agent, operation, assigned, active):
        score = torch.einsum("bid,bod->bio", agent, operation) / agent.shape[-1]**.5
        score = score.masked_fill(~active[:, None], -1e4)
        weights = score.softmax(-1) * active[:, None]
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        return weights * assigned[..., None]

    @staticmethod
    def _noise(process_noise, name, reference, slot=None):
        if process_noise is None or name not in process_noise:
            return torch.zeros_like(reference)
        value = process_noise[name]
        if slot is not None:
            value = value[:, slot]
        if value.shape != reference.shape:
            raise ValueError(f"process noise {name!r} has shape {tuple(value.shape)}, expected {tuple(reference.shape)}")
        return value.to(dtype=reference.dtype, device=reference.device)

    @staticmethod
    def _event_value(probability, process_noise, slot, mode, temperature,
                     probability_temperature):
        if mode == "mean":
            return probability
        if process_noise is None or "release_uniform" not in process_noise:
            raise ValueError(f"{mode} event rollout requires release_uniform")
        uniform = process_noise["release_uniform"][:, slot].to(
            dtype=probability.dtype, device=probability.device).clamp(1e-6, 1-1e-6)
        if uniform.shape != probability.shape:
            raise ValueError("release_uniform shape mismatch")
        if not torch.is_tensor(probability_temperature):
            probability_temperature = probability.new_tensor(
                float(probability_temperature))
        calibrated_logit = (torch.logit(probability.clamp(1e-6, 1-1e-6))
                            / probability_temperature.to(probability.dtype))
        score = calibrated_logit + torch.log(uniform) - torch.log1p(-uniform)
        if mode == "relaxed":
            return torch.sigmoid(score / float(temperature))
        if mode == "hard":
            return (score > 0).to(probability.dtype)
        raise ValueError(f"unknown event mode: {mode}")

    def _initial_phase(self, inputs, operation_latent, human_latent, hcommit,
                       op_state, progress):
        subtask = inputs["human_observation"][:, -1, :, 5:14].clamp_min(0)
        human_phase = torch.einsum("bhs,sp->bhp", subtask, self.subtask_phase)
        pooled = torch.einsum("bho,bhp->bop", hcommit, human_phase)
        assigned = hcommit.sum(1)[..., None]
        pooled = pooled / assigned.clamp_min(1e-8)
        prior = pooled.new_tensor([.70, .10, .10, .10, 0.])[None, None]
        evidence = torch.where(assigned > 1e-6, pooled, prior.expand_as(pooled))
        human_context = torch.einsum("bho,bhd->bod", hcommit, human_latent)
        human_context = human_context / assigned.clamp_min(1e-8)
        residual_input = torch.cat([operation_latent, human_context,
                                    torch.log(evidence.clamp_min(1e-5))], -1)
        phase = (torch.log(evidence.clamp_min(1e-5))
                 + .25*self.phase_residual(residual_input)).softmax(-1)
        completed = op_state[..., 3:4]
        phase = phase*(1-completed) + F.one_hot(
            torch.full_like(op_state[..., 3], DONE, dtype=torch.long), len(PHASES)).to(phase)*completed
        late = torch.cat([torch.zeros_like(progress).expand(-1, -1, 3),
                          progress, torch.zeros_like(progress)], -1)
        phase = (phase + .25*late)
        return phase/phase.sum(-1, keepdim=True).clamp_min(1e-8)

    def _phase_service(self, latent_operation, components, available, processing,
                       agv_selected):
        gates = .75 + .5*torch.sigmoid(self.role_gate(latent_operation))
        gated = components*gates
        human, agv, machine, gantry = [gated[..., i:i+1] for i in range(4)]
        human_available, agv_available, machine_available, gantry_available = [
            available[..., i:i+1] for i in range(4)]
        human_gantry = 2*human*gantry/(human+gantry+1e-8)
        transport = torch.where(agv_selected[..., None], agv, human_gantry)
        transport_available = torch.where(
            agv_selected[..., None], agv_available, gantry_available)
        prepare_service = human*human_available
        automatic_service = torch.where(
            processing[..., None], machine*machine_available,
            transport*transport_available)
        wait_available = torch.where(
            processing[..., None], gantry_available, transport_available)
        wait_service = wait_available*torch.sigmoid(self.wait_release(latent_operation))
        logistic_handoff = torch.where(
            agv_selected[..., None], human*human_available,
            human_gantry*human_available*gantry_available)
        handoff_service = torch.where(
            processing[..., None], human_gantry*human_available*gantry_available,
            logistic_handoff)
        phase_service = torch.cat([prepare_service, automatic_service,
                                   wait_service, handoff_service,
                                   torch.zeros_like(prepare_service)], -1)
        phase_scale = torch.cat([
            F.softplus(self.phase_service_scale(latent_operation)),
            torch.ones_like(prepare_service)], -1)
        phase_service = phase_service*phase_scale
        processing_roles = components.new_tensor([
            [1., 0., 0., 0.], [0., 0., 1., 0.],
            [0., 0., 0., 1.], [.5, 0., 0., .5], [0., 0., 0., 0.]])
        logistic_agv_roles = components.new_tensor([
            [1., 0., 0., 0.], [0., 1., 0., 0.],
            [0., 1., 0., 0.], [1., 0., 0., 0.], [0., 0., 0., 0.]])
        logistic_gantry_roles = components.new_tensor([
            [1., 0., 0., 0.], [.5, 0., 0., .5],
            [0., 0., 0., 1.], [.5, 0., 0., .5], [0., 0., 0., 0.]])
        logistic_roles = torch.where(agv_selected[..., None, None],
                                     logistic_agv_roles, logistic_gantry_roles)
        roles = torch.where(processing[..., None, None], processing_roles,
                            logistic_roles)
        return phase_service, roles, gates

    def forward(self, inputs, *, initial_fatigue_override=None, process_noise=None,
                event_mode="mean", event_temperature=.35,
                event_probability_temperature=1.):
        if set(inputs) != set(INPUT_KEYS):
            raise ValueError("forward accepts exactly the deployment input whitelist")
        if event_mode not in {"mean", "relaxed", "hard"}:
            raise ValueError("event_mode must be mean, relaxed, or hard")
        hobs = inputs["human_observation"]
        latent = {k: self.encoders[k](hobs[..., list(HUMAN_OPERATION_CHANNELS)] if k == "human"
                  else inputs[k+"_history"]) for k in ENTITIES}
        latent["human"] = latent["human"] + self.capacity(inputs["static_human_capacity"][..., None])
        initial = self.initial_fatigue(inputs)
        fatigue = initial if initial_fatigue_override is None else initial_fatigue_override
        if fatigue.shape != initial.shape:
            raise ValueError("fatigue override must match [batch,5,1]")
        fatigue = torch.sigmoid(torch.logit(fatigue.clamp(1e-5, 1-1e-5))
                                + self._noise(process_noise, "initial_fatigue", fatigue))
        op_state = inputs["operation_history"][:, -1, :, :4]
        progress = inputs["operation_history"][:, -1, :, 4:5]
        branch_completed = op_state[..., 3:4] > .5
        progress = torch.where(op_state[..., 2:3] > .5,
            torch.sigmoid(torch.logit(progress.clamp(1e-5, 1-1e-5))
                          + self.initial_progress_delta(latent["operation"])), progress)
        active = op_state[..., 2] > .5
        hcommit = self._initial_assignment(latent["human"], latent["operation"], hobs[:, -1, :, 21], active)
        acommit = self._initial_assignment(latent["agv"], latent["operation"],
                                          1-inputs["agv_history"][:, -1, :, 2], active)
        mcommit = resource_commit(torch.zeros_like(self.machine_adjacency)[None].expand(len(hobs), -1, -1),
                                  self.machine_adjacency, active.float())
        mcommit = mcommit * inputs["machine_history"][:, -1, :, 1:3].sum(-1, keepdim=True)
        initial_gantry_adjacency = self.gantry_adjacency
        gcommit = resource_commit(
            torch.zeros_like(initial_gantry_adjacency)[None].expand(len(hobs), -1, -1),
            initial_gantry_adjacency, active.float())
        gcommit = gcommit * inputs["gantry_history"][:, -1, :, 3:5].sum(-1, keepdim=True)
        phase = self._initial_phase(
            inputs, latent["operation"].detach(), latent["human"].detach(),
            hcommit.detach(), op_state.detach(), progress.detach())
        result = {"initial_fatigue": initial,
                  "latent_relational_effect_gate": torch.sigmoid(
                      self.effect_gate_logits)[None].expand(len(initial), -1)}
        outputs, mechanism_trace = {}, []
        for t in range(6):
            ha, aa = inputs["plan_human_action"][:, t], inputs["plan_agv_action"][:, t]
            if not self.use_plan:
                ha = torch.zeros_like(ha)
                aa = torch.zeros_like(aa)
            hcommit = commit(hcommit, ha, inputs["plan_human_operation"][:, t])
            acommit = commit(acommit, aa, inputs["plan_agv_operation"][:, t])
            dispatch = inputs["plan_operation_dispatch"][:, t]
            defer = inputs["plan_defer"][:, t]
            if not self.use_plan:
                dispatch = torch.zeros_like(dispatch)
                defer = torch.zeros_like(defer)
            newly_dispatched = dispatch*(1-op_state[..., 2]-op_state[..., 3]).clamp(0, 1)
            prepare = F.one_hot(torch.full_like(dispatch, PREPARE, dtype=torch.long),
                                len(PHASES)).to(phase)
            phase = phase*(1-newly_dispatched[..., None]) + prepare*newly_dispatched[..., None]
            stage_mask = torch.arange(60, device=dispatch.device) % 12
            processing_mask = (stage_mask % 2 == 1)[None, :]
            live_request = torch.maximum(op_state[..., 2], dispatch)
            agv_committed = acommit.sum(1) > 0
            machine_request = live_request*processing_mask
            gantry_need = live_request*(~processing_mask)*(~agv_committed)
            mcommit = resource_commit(
                mcommit, self.machine_adjacency, machine_request)
            gcommit = resource_commit(
                gcommit, self.gantry_adjacency, gantry_need)
            time = self.time.weight[t][None, None]
            plan = {"human": self.haction(ha), "agv": self.aaction(aa),
                    "operation": self.dispatch(dispatch[..., None]) + self.defer(defer)[:, None],
                    "machine": self.dispatch(torch.einsum("bmo,bo->bm", mcommit, dispatch)[..., None])
                               + self.defer(defer)[:, None],
                    "gantry": self.dispatch(torch.einsum("bgo,bo->bg", gcommit, dispatch)[..., None])
                              + self.defer(defer)[:, None]}
            if not self.coupled:
                latent["human"] = latent["human"] + self.fatigue_context(fatigue)
            adjacency = {"human": hcommit, "agv": acommit, "machine": mcommit, "gantry": gcommit}
            messages = {k: torch.einsum("bio,bod->bid", a, latent["operation"])
                        for k, a in adjacency.items()}
            messages["operation"] = sum(torch.einsum("bio,bid->bod", a, latent[k])
                                        for k, a in adjacency.items())
            global_context = torch.stack([v.mean(1) for v in latent.values()]).mean(0)[:, None]
            for k, state in list(latent.items()):
                n = state.shape[1]
                message = self.messages[k](torch.cat([messages[k], plan[k], time.expand(len(hobs), n, -1),
                                                      global_context.expand(-1, n, -1)], -1))
                latent[k] = self.updates[k](message.reshape(-1, self.d_model),
                                           state.reshape(-1, self.d_model)).reshape_as(state)
            out = {name+"_logits": head(latent[name.split("_")[0]]) for name, head in self.cat_heads.items()}
            raw = {name: head(latent[name.split("_")[0]]) for name, head in self.point_heads.items()}
            for k in ("human", "agv", "gantry"):
                out[k+"_position_mean"] = raw[k+"_position"] * getattr(self, k+"_pos_scale") + getattr(self, k+"_pos_mean")
            out["agv_route_mean"] = torch.sigmoid(raw["agv_route"])
            rho = self.occupancy(latent["human"]).softmax(-1)
            mode_load = torch.sigmoid(self.mode_load(latent["human"]))
            exposure = (rho * mode_load).sum(-1, keepdim=True)
            if self.coupled:
                live = torch.maximum(op_state[..., 2], dispatch).detach()
                busy = torch.einsum("bho,bo->bh", hcommit.detach(), live).clamp(0, 1)[..., None]
                kappa = torch.sigmoid(self.busy_exposure(latent["human"]))
                exposure = 1-(1-exposure)*(1-kappa*busy)
            productive = (rho * torch.sigmoid(self.productive_fraction(latent["human"]))
                          * rho.new_tensor([0., 1., 1., 1., 1.])).sum(-1, keepdim=True)
            rates = .05 * F.softplus(self.rates(latent["human"]))
            accumulation = rates[..., :1] * exposure
            recovery = rates[..., 1:] * (1-exposure)
            accumulation = accumulation * torch.exp(self._noise(process_noise, "accumulation", accumulation, t).clamp(-4, 4))
            recovery = recovery * torch.exp(self._noise(process_noise, "recovery", recovery, t).clamp(-4, 4))
            accumulation = accumulation * torch.exp(self._noise(process_noise, "param_accumulation", accumulation).clamp(-4, 4))
            recovery = recovery * torch.exp(self._noise(process_noise, "param_recovery", recovery).clamp(-4, 4))
            next_fatigue = fatigue_step(fatigue, accumulation, recovery)
            human_state = latent["human"]
            eta_parameters = (self.eta_global[None, None]
                              + .35*torch.tanh(self.eta_context(human_state)))
            eta_threshold = .35 + .40*torch.sigmoid(eta_parameters[..., :1])
            eta_sensitivity = .5 + 5.5*torch.sigmoid(eta_parameters[..., 1:2])
            eta_threshold = eta_threshold + self._noise(process_noise, "param_threshold", eta_threshold)
            eta_sensitivity = eta_sensitivity * torch.exp(self._noise(process_noise, "param_sensitivity", eta_sensitivity).clamp(-4, 4))
            eta_minimum = .45 + .17*torch.sigmoid(eta_parameters[..., 2:3])
            eta_sigma = .02 + F.softplus(self.eta_uncertainty(human_state))
            physiological_eta = expected_efficiency(
                fatigue.detach(), eta_threshold, eta_sensitivity, eta_minimum, eta_sigma)
            quantization = .9 + .1*torch.sigmoid(
                self.duration_quantization(human_state))
            realized_service_eta = physiological_eta*quantization
            if t == 0:
                horizon_start_eta = realized_service_eta
            feedback_eta = ((realized_service_eta/horizon_start_eta.clamp_min(1e-3)).clamp(max=1.)
                            * horizon_start_eta**FEEDBACK_ABSOLUTE_EXPONENT)
            applied_service_eta = (torch.ones_like(realized_service_eta)
                                   if self.variant == "coupled_no_feedback"
                                   else feedback_eta)
            human_work = productive * applied_service_eta * F.softplus(self.service(latent["human"]))
            human_work = human_work * torch.exp(self._noise(process_noise, "human_service", human_work, t).clamp(-4, 4))
            human_operation_work = torch.einsum("bho,bhd->bod", hcommit, human_work)
            operation_work = [human_operation_work]
            operation_available = [hcommit.sum(1) > 0]
            automatic_work = {}
            for k, allocation in (("agv", acommit), ("machine", mcommit), ("gantry", gcommit)):
                automatic = F.softplus(self.service(latent[k])) * torch.sigmoid(self.auto_phase(latent[k]))
                automatic = automatic * torch.exp(self._noise(process_noise, "auto_"+k, automatic, t).clamp(-4, 4))
                automatic_work[k] = torch.einsum("bro,brd->bod", allocation, automatic)
                operation_work.append(automatic_work[k])
                operation_available.append(allocation.sum(1) > 0)
            components = torch.cat(operation_work, -1)
            available = torch.stack(operation_available, -1)
            stage = torch.arange(60, device=components.device) % 12
            processing = (stage % 2 == 1)[None, :]
            agv_selected = available[..., 1]
            phase_service, phase_role_template, role_gates = self._phase_service(
                latent["operation"].detach(), components.detach(), available,
                processing, agv_selected)
            assigned = hcommit.sum(1, keepdim=False)[..., None]
            operation_eta = torch.einsum("bho,bhd->bod", hcommit, applied_service_eta)
            operation_eta = torch.where(
                assigned > 0, operation_eta/assigned.clamp_min(1e-8),
                torch.ones_like(operation_eta))
            running_or_dispatched = torch.maximum(op_state[..., 2:3], dispatch[..., None])
            generic = (F.softplus(self.generic_operation_service(latent["operation"]))
                       * running_or_dispatched * operation_eta)

            hazard_rate = phase_service[..., :DONE] * (
                .25 + F.softplus(self.phase_hazard(
                    latent["operation"].detach())))
            hazard_noise = self._noise(
                process_noise, "completion", running_or_dispatched, t).clamp(-4, 4)
            hazard_rate = hazard_rate*torch.exp(hazard_noise)
            phase_transition_hazard = torch.cat([
                -torch.expm1(-hazard_rate), torch.zeros_like(hazard_rate[..., :1])], -1)
            role_weights = torch.einsum("bop,bopk->bok", phase, phase_role_template)
            terminal_transition_probability = (
                phase[..., HANDOFF:HANDOFF+1]
                * phase_transition_hazard[..., HANDOFF:HANDOFF+1])
            bottleneck_fraction = torch.sigmoid(self.role_bottleneck(latent["operation"]))
            completion = torch.sigmoid(self.completion(latent["operation"]) + hazard_noise)
            generic_advance = -torch.expm1(
                -generic*F.softplus(self.work_map(latent["operation"])))
            resource_input = torch.cat([
                latent["operation"].detach(), components,
                available.to(components.dtype)], -1)
            resource_direction = (torch.tanh(
                self.resource_progress_residual(resource_input))
                if self.coupled and self.use_resource_events
                else torch.zeros_like(generic_advance))
            resource_progress_residual = torch.where(
                resource_direction >= 0,
                .25*resource_direction*(1-generic_advance),
                .25*resource_direction*generic_advance)
            base_advance = (generic_advance+resource_progress_residual).clamp(0, 1)
            phase_input = torch.cat([
                latent["operation"].detach(), phase, phase_service,
                available.to(phase.dtype)], -1)
            direction = (torch.tanh(self.phase_progress_residual(phase_input))
                if self.coupled and self.use_phase_dynamics
                else torch.zeros_like(base_advance))
            phase_progress_residual = torch.where(
                direction >= 0,
                .25*direction*(1-base_advance),
                .25*direction*base_advance)
            advance = (base_advance+phase_progress_residual).clamp(0, 1)
            if not self.coupled:
                advance = torch.sigmoid(raw["operation_progress"]
                                        + self._noise(process_noise, "typed_progress", raw["operation_progress"], t))
                fatigue = torch.sigmoid(torch.logit(fatigue.clamp(1e-5, 1-1e-5))
                                         + .1*raw["human_bounded"][..., 1:2]
                                         + self._noise(process_noise, "typed_fatigue", fatigue, t))
                intensity = torch.sigmoid(raw["human_bounded"][..., :1]
                                          + self._noise(process_noise, "typed_intensity", fatigue, t))
                predicted_efficiency = torch.sigmoid(raw["human_bounded"][..., 2:3]
                                                     + self._noise(process_noise, "typed_efficiency", fatigue, t))
                bounded = torch.cat([intensity, fatigue, predicted_efficiency], -1)
                progress = progress + (1-progress)*advance
                release = out["operation_status_logits"].softmax(-1)[..., 3]
            else:
                fatigue = next_fatigue
                bounded = torch.cat([exposure * torch.sigmoid(raw["human_bounded"][..., :1]), fatigue,
                                     efficiency(fatigue, eta_threshold, eta_sensitivity,
                                                eta_minimum)], -1)
                running = op_state[..., 2] + dispatch*(1-op_state[..., 3]-op_state[..., 2]).clamp_min(0)
                release_probability = (advance*completion)[..., 0].clamp(0, 1)
                release = self._event_value(release_probability, process_noise, t,
                                            event_mode, event_temperature,
                                            event_probability_temperature)
                event = running * release
                completed = op_state[..., 3] + event
                progress = progress + (1-progress)*running[..., None]*(advance+(1-advance)*release[..., None])
                running = running - event
                phase_departure = phase*phase_transition_hazard
                next_phase = advance_phase(phase, phase_transition_hazard)
                done_phase = F.one_hot(
                    torch.full_like(release, DONE, dtype=torch.long), len(PHASES)).to(phase)
                phase = next_phase*(1-event[..., None]) + done_phase*event[..., None]
                bundled = event * torch.sigmoid(self.bundled_handoff(latent["operation"]))[..., 0]
                eligibility = torch.isin(torch.arange(60, device=event.device) % 12,
                                         event.new_tensor([1, 3, 5, 7, 9], dtype=torch.long))
                bundled = bundled * eligibility
                skip = torch.cat([torch.zeros_like(bundled[:, :1]), bundled[:, :-1]], -1)
                skip = skip*(1-completed-running).clamp_min(0)
                completed = completed + skip
                progress = progress + (1-progress)*skip[..., None]
                predecessor = torch.cat([torch.ones_like(completed.reshape(-1, 5, 12)[..., :1]),
                                         completed.reshape(-1, 5, 12)[..., :-1]], -1).reshape(-1, 60)
                residual = (1-completed-running).clamp_min(0)
                ready = residual * torch.maximum(op_state[..., 1], predecessor)
                op_state = torch.stack([residual-ready, ready, running, completed], -1)
                out["operation_status_logits"] = op_state.clamp_min(1e-8).log()
            machine_active = out["machine_status_logits"].softmax(-1)[..., 1:2]
            tick_probability = machine_active * torch.sigmoid(self.tick_occurrence(latent["machine"]))
            out["machine_tick_positive_probability"] = tick_probability
            out["machine_elapsed_positive_mean"] = 1 + F.softplus(raw["machine_elapsed"])
            out["machine_elapsed_mean"] = tick_probability * out["machine_elapsed_positive_mean"]
            margin = 1e-5
            out["human_bounded_mean"] = margin+(1-2*margin)*bounded
            out["operation_progress_mean"] = margin+(1-2*margin)*progress
            out["operation_progress_mean"] = torch.where(branch_completed,
                                                           torch.ones_like(progress), out["operation_progress_mean"])
            out["operation_lower_bound"] = branch_completed.to(progress.dtype)
            out.update({"latent_occupancy": rho, "latent_exposure": exposure,
                        "latent_human_work": human_work,
                        "latent_physiological_eta": physiological_eta,
                        "latent_realized_service_eta": realized_service_eta,
                        "latent_service_eta": applied_service_eta,
                        "latent_duration_quantization": quantization,
                        "latent_eta_threshold": eta_threshold,
                        "latent_eta_sensitivity": eta_sensitivity,
                        "latent_eta_minimum": eta_minimum,
                        "latent_accumulation": accumulation, "latent_recovery": recovery,
                        "latent_completion_probability": completion,
                        "latent_release_probability": release_probability if self.coupled else release,
                        "latent_release_event": release,
                        "latent_role_weights": role_weights,
                        "latent_role_gates": role_gates,
                        "latent_role_bottleneck": bottleneck_fraction,
                        "latent_resource_work": components,
                        "latent_resource_progress_residual": resource_progress_residual,
                        "latent_phase_probability": phase,
                        "latent_phase_service": phase_service,
                        "latent_phase_transition_hazard": phase_transition_hazard,
                        "latent_phase_role_template": phase_role_template,
                        "latent_terminal_transition_probability": terminal_transition_probability,
                        "latent_phase_progress_residual": phase_progress_residual,
                        "latent_human_commitment": hcommit,
                        "latent_agv_commitment": acommit,
                        "latent_machine_commitment": mcommit, "latent_gantry_commitment": gcommit})
            assigned_trace = hcommit.sum(1)[..., None]
            op_fatigue = torch.einsum("bho,bhd->bod", hcommit, fatigue)
            op_physiological_eta = torch.einsum(
                "bho,bhd->bod", hcommit, physiological_eta)
            op_service_eta = torch.einsum(
                "bho,bhd->bod", hcommit, applied_service_eta)
            op_human_work = torch.einsum("bho,bhd->bod", hcommit, human_work)
            denominator = assigned_trace.clamp_min(1.)
            op_fatigue = op_fatigue/denominator
            op_physiological_eta = op_physiological_eta/denominator
            op_service_eta = op_service_eta/denominator
            op_human_work = op_human_work/denominator
            release_trace = (release_probability if self.coupled else release)[..., None]
            mechanism_trace.append(torch.cat([
                phase, components, available.to(components.dtype),
                op_fatigue, op_physiological_eta, op_service_eta,
                op_human_work, generic_advance, resource_progress_residual,
                phase_progress_residual, advance, progress, release_trace,
            ], -1).detach())
            for k in ENTITIES:
                out[k+"_features"] = latent[k]
            for key, value in out.items():
                outputs.setdefault(key, []).append(value)
            latent["operation"] = latent["operation"] + self.state_feedback(torch.cat([
                out["operation_status_logits"].softmax(-1), progress], -1))
            hcommit = hcommit*(1-release[:, None])
            acommit, mcommit, gcommit = [a*(1-release[:, None])
                                         for a in (acommit, mcommit, gcommit)]
        result.update({k: torch.stack(v, 1) for k, v in outputs.items()})
        trace = torch.stack(mechanism_trace, 1)
        if trace.shape[-1] != MECHANISM_TRACE_DIM:
            raise RuntimeError("internal mechanism trace contract changed")
        result["latent_effect_mechanism_trace"] = trace
        result["direct_effect_score"] = self.candidate_effect_score(inputs, trace)
        return result
