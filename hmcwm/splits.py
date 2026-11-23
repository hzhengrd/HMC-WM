"""Input-only strata of decision states (route stage x fatigue band), used for stratified bootstrap."""
from __future__ import annotations

import numpy as np


def family_input_summary(batch, family_id):
    """Route stage (0-11) of the dispatched or running operation and the median observed fatigue proxy."""
    mask = batch.metadata["family_id"] == family_id
    dispatch = batch.inputs["plan_operation_dispatch"][mask].sum(axis=(0, 1))
    if float(dispatch.max()) > 0:
        operation = int(dispatch.argmax())
    else:
        operation = int(batch.inputs["operation_history"][mask, -1, :, 1:3].sum(axis=(0, 2)).argmax())
    observation = batch.inputs["human_observation"][mask, -1]
    valid = observation[..., 15] > .5
    fatigue_proxy = float(np.median(observation[..., 14][valid])) if valid.any() else .5
    return operation % 12, fatigue_proxy


def family_strata(batch, fatigue_bands=4):
    """Task index and within-task fatigue-proxy rank band of every decision state; no label is read."""
    by_task = {}
    for fid in np.unique(batch.metadata["family_id"]):
        task, fatigue = family_input_summary(batch, fid)
        by_task.setdefault(task, []).append((fatigue, int(fid)))
    strata = {}
    for task, members in by_task.items():
        ordered = sorted(members)
        for rank, (fatigue, fid) in enumerate(ordered):
            strata[fid] = {"task_index": task, "fatigue_proxy": fatigue,
                           "fatigue_rank_band": rank*fatigue_bands//len(ordered)}
    return strata


def bootstrap_groups(batch, family_ids, *, by_band):
    strata = family_strata(batch)
    return np.array([4*strata[int(f)]["task_index"] + (strata[int(f)]["fatigue_rank_band"] if by_band else 0)
                     for f in family_ids])
