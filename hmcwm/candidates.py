"""Candidate-schedule generator of HMC-Bench.

At a decision point the generator builds K (default 8) candidate schedules over a T-slot horizon from the dispatches
that are feasible at that moment. Each candidate is a short prefix of actions (dispatch an operation to a worker,
optionally with an AGV; reserve a worker for rest; or defer) padded with "no new command" slots. The candidates are
chosen to differ in the decisions that matter for production and fatigue: which worker performs the target operation,
whether an AGV assists a logistic step, when the operation starts, whether a fatigued worker rests first, and which
operations run concurrently.

Stages are numbered 1-12 along the route of a batch; odd stages are logistic (material transport by a worker with a
gantry crane or an AGV) and even stages are processing. Operation index o = 12 * batch + stage - 1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DISPATCH, DEFER, REST = "dispatch", "defer", "rest"


@dataclass(frozen=True)
class Action:
    kind: str
    batch: int | None = None
    stage: int | None = None
    worker: int | None = None
    agv: int | None = None

    @property
    def operation(self):
        return None if self.kind != DISPATCH else 12 * self.batch + self.stage - 1


NO_COMMAND = Action(DEFER)


def is_logistic(stage):
    return stage % 2 == 1


def enumerate_dispatches(ready_operations, free_workers, qualified, free_stations, free_agvs, free_gantries):
    """Feasible dispatches at a decision point.

    ready_operations: (batch, stage) pairs whose predecessor is complete and which have no running task.
    qualified(worker, stage) -> bool: worker skill reaches the qualification threshold for the stage.
    free_stations(stage) -> bool: a workstation of the stage's machine group is free (logistic stages) or holds
    material ready for this stage (processing stages). Logistic stages also need a free gantry; they may be performed
    by the worker alone or with any free AGV.
    """
    result = []
    for batch, stage in ready_operations:
        if not free_stations(stage) or (is_logistic(stage) and free_gantries == 0):
            continue
        agvs = [None] + (sorted(free_agvs) if is_logistic(stage) else [])
        for worker in free_workers:
            if qualified(worker, stage):
                result.extend(Action(DISPATCH, batch, stage, worker, agv) for agv in agvs)
    return sort_dispatches(result)


def sort_dispatches(dispatches):
    return sorted(set(dispatches), key=lambda a: (a.batch, a.stage, a.worker, -1 if a.agv is None else a.agv))


class GenerationError(RuntimeError):
    pass


def generate_candidates(dispatches, free_workers, fatigue_proxy, *, target_stage=None, horizon=6, count=8,
                        strict=True):
    """K candidate schedules (lists of `horizon` actions) built around a target stage.

    dispatches: feasible dispatches (see `enumerate_dispatches`). free_workers: workers that are free now, in a fixed
    order (rest candidates are drawn from them). fatigue_proxy: worker -> latest observed fatigue proxy; the most
    fatigued free worker is the first rest candidate. target_stage: stage that every candidate must dispatch (None:
    any feasible stage). With strict=True the candidate set must satisfy the diversity requirements of HMC-Bench,
    otherwise GenerationError is raised.
    """
    dispatches = sort_dispatches(dispatches)
    if not dispatches:
        raise GenerationError("no feasible dispatch")
    targets = [a for a in dispatches if a.stage == target_stage] if target_stage is not None else list(dispatches)
    if not targets:
        raise GenerationError(f"target stage {target_stage} is not feasible")
    target_logistic = target_stage is not None and is_logistic(target_stage)
    target_agvs = {a.agv for a in targets if a.agv is not None}
    branch_agvs = {a.agv for a in dispatches if a.agv is not None}
    _require_two_assignments(dispatches, targets, target_stage, count)

    def compatible_pair():
        for first in targets:
            for second in dispatches:
                if (first.batch, first.stage) == (second.batch, second.stage) or first.worker == second.worker:
                    continue
                if first.agv is not None and second.agv is not None and first.agv == second.agv:
                    continue
                return first, second
        return None

    templates, signatures = [], set()

    def add(prefix):
        if len(templates) >= count or len(prefix) > horizon:
            return
        plan = list(prefix) + [NO_COMMAND] * (horizon - len(prefix))
        key = tuple(plan)
        if key not in signatures:
            signatures.add(key)
            templates.append(plan)

    # 1. immediate dispatch of the target with different workers and transport modes (up to three)
    modes, workers = set(), set()
    for seed in targets:
        mode = "worker" if seed.agv is None else f"agv{seed.agv}"
        if mode not in modes or seed.worker not in workers:
            add([seed])
            modes.add(mode)
            workers.add(seed.worker)
        if len(templates) >= min(3, count):
            break
    # 2. rest control: the most fatigued free worker rests, then the target starts; 3. defer control
    rest_worker = max(free_workers, key=lambda w: float(fatigue_proxy.get(w, 0.0))) if free_workers else None
    if rest_worker is not None:
        add([Action(REST, worker=rest_worker), targets[0]])
    add([NO_COMMAND, targets[-1]])
    # 4. processing target plus a concurrent AGV-assisted dispatch, for every AGV available at the decision point
    if not target_logistic and branch_agvs:
        for agv in sorted(branch_agvs):
            other = next((a for a in dispatches if a.agv == agv
                          and any(t.batch != a.batch and t.worker != a.worker for t in targets)), None)
            if other is None:
                raise GenerationError(f"AGV {agv} is available but has no compatible concurrent dispatch")
            target = next(t for t in targets if t.batch != other.batch and t.worker != other.worker)
            add([target, other])
    # 5. two operations in both orders
    pair = compatible_pair()
    if pair is not None:
        add([pair[0], pair[1]])
        add([pair[1], pair[0]])
    # 6. logistic target: worker-only and every AGV-assisted variant
    if target_logistic:
        worker_only = next((a for a in targets if a.agv is None), None)
        if worker_only is None or not target_agvs:
            raise GenerationError("logistic target lacks worker-only and AGV-assisted variants")
        add([worker_only])
        for agv in sorted(target_agvs):
            add([next(a for a in targets if a.agv == agv)])
    # 7. fillers: delayed starts, two-dispatch prefixes, rest of other free workers
    for delay in range(1, horizon):
        for seed in targets:
            add([NO_COMMAND] * delay + [seed])
    for first in targets:
        for second in dispatches:
            if first != second and first.batch != second.batch and first.worker != second.worker:
                add([first, second])
    if rest_worker is not None:
        for worker in free_workers:
            for seed in targets:
                add([Action(REST, worker=worker), seed])

    if len(templates) < count:
        raise GenerationError(f"only {len(templates)} distinct candidates, {count} required")
    if strict:
        _check_diversity(templates[:count], target_stage, target_logistic, target_agvs, branch_agvs, count)
    return templates[:count]


def _require_two_assignments(dispatches, targets, target_stage, count):
    covered_ops, covered_workers, covered_agvs, seeds = set(), set(), set(), []
    remaining = list(targets) + [a for a in dispatches if a not in targets] if target_stage is not None \
        else list(dispatches)
    while remaining and len(seeds) < max(count, 12):
        def key(a):
            score = (int(a.stage == target_stage), int((a.batch, a.stage) not in covered_ops),
                     int(a.worker not in covered_workers), int(a.agv is not None and a.agv not in covered_agvs),
                     int(a.agv is not None))
            return tuple(-s for s in score) + (a.batch, a.stage, a.worker, -1 if a.agv is None else a.agv)
        chosen = min(remaining, key=key)
        seeds.append(chosen)
        covered_ops.add((chosen.batch, chosen.stage))
        covered_workers.add(chosen.worker)
        if chosen.agv is not None:
            covered_agvs.add(chosen.agv)
        remaining.remove(chosen)
    if len(seeds) < 2:
        raise GenerationError("fewer than two feasible production assignments")


def _check_diversity(plans, target_stage, target_logistic, target_agvs, branch_agvs, count):
    delayed = sum(p[0].kind in (DEFER, REST) and any(a.kind == DISPATCH for a in p[1:]) for p in plans)
    if delayed < 2:
        raise GenerationError("the set needs at least two delayed or rest-first candidates")
    if target_stage is None:
        return
    if sum(any(a.stage == target_stage for a in p) for p in plans) != count:
        raise GenerationError("every candidate must dispatch the target stage")
    assignments = {(a.worker, a.agv) for p in plans for a in p if a.kind == DISPATCH and a.stage == target_stage}
    minimum = max(2, 1 + len(target_agvs)) if target_logistic else 2
    if len(assignments) < minimum or len({w for w, _ in assignments}) < 2:
        raise GenerationError("the target must be assigned to at least two workers and every transport mode")
    if target_logistic and (None not in {g for _, g in assignments} or {g for _, g in assignments if g is not None}
                            != target_agvs):
        raise GenerationError("a logistic target needs the worker-only and every AGV-assisted variant")
    if {a.agv for p in plans for a in p if a.kind == DISPATCH and a.agv is not None} != branch_agvs:
        raise GenerationError("every AGV available at the decision point must appear in the set")


def generate_with_fallback(dispatches, free_workers, fatigue_proxy, *, horizon=6, counts=(8, 6, 4)):
    """Rolling-horizon use: no target first, then each feasible stage as target, with decreasing set sizes."""
    stages = sorted({a.stage for a in dispatches})
    last = None
    for count in counts:
        for target in [None] + stages:
            try:
                return generate_candidates(dispatches, free_workers, fatigue_proxy, target_stage=target,
                                           horizon=horizon, count=count)
            except GenerationError as error:
                last = error
    raise GenerationError(f"no candidate set could be generated: {last}")


def plan_tensors(plan, workers=5, agvs=2, operations=60):
    """Schedule tensors of one candidate in the HMC-Bench input format."""
    horizon = len(plan)
    out = {"plan_human_action": np.zeros((horizon, workers), np.int64),
           "plan_human_operation": np.full((horizon, workers), -1, np.int64),
           "plan_agv_action": np.zeros((horizon, agvs), np.int64),
           "plan_agv_operation": np.full((horizon, agvs), -1, np.int64),
           "plan_defer": np.zeros((horizon, 1), np.float32),
           "plan_operation_dispatch": np.zeros((horizon, operations), np.float32)}
    for h, action in enumerate(plan):
        if action.kind == DEFER:
            out["plan_defer"][h, 0] = 1.0
        elif action.kind == REST:
            out["plan_human_action"][h, action.worker] = 3
        else:
            out["plan_human_action"][h, action.worker] = 2
            out["plan_human_operation"][h, action.worker] = action.operation
            out["plan_operation_dispatch"][h, action.operation] = 1.0
            if action.agv is not None:
                out["plan_agv_action"][h, action.agv] = 2
                out["plan_agv_operation"][h, action.agv] = action.operation
    return out
