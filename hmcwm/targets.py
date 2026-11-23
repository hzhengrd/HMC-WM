"""Prediction targets: the state channels of each entity and the three decision outcomes."""
from __future__ import annotations

from typing import Any

import numpy as np

OUTCOMES = ("progress_gain", "fatigue_mean", "fatigue_peak")
CONTINUOUS = {
    "human_position": ("future_human", slice(0, 2)),
    "human_bounded": ("future_human", slice(14, 17)),
    "agv_position": ("future_agv", slice(0, 2)),
    "agv_route": ("future_agv", slice(5, 6)),
    "machine_elapsed": ("future_machine", slice(4, 5)),
    "gantry_position": ("future_gantry", slice(0, 2)),
    "operation_progress": ("future_operation", slice(4, 5)),
}
CATEGORICAL = {
    "human_physical": ("future_human", slice(2, 7)),
    "human_allocation": ("future_human", slice(7, 11)),
    "human_navigation": ("future_human", slice(11, 14)),
    "agv_mode": ("future_agv", slice(2, 5)),
    "agv_navigation": ("future_agv", slice(6, 9)),
    "machine_status": ("future_machine", slice(0, 4)),
    "gantry_status": ("future_gantry", slice(2, 6)),
    "operation_status": ("future_operation", slice(0, 4)),
}


def fit_state_reference(train) -> dict[str, Any]:
    if train.split != "train":
        raise PermissionError("the state reference must be fitted on training families")
    scales = {}
    for name, (field, channels) in CONTINUOUS.items():
        target = train.labels[field][..., channels].astype(np.float64)
        scales[name] = np.maximum(target.std(axis=tuple(range(target.ndim - 1))), 0.01).tolist()
    return {"standard_deviation_floor": 0.01, "scales": scales}


def rollout_outcomes(batch) -> dict[str, np.ndarray]:
    """Realized decision outcomes of every row: horizon progress gain and mean / peak worker fatigue."""
    current_operation = batch.inputs["operation_history"][:, -1]
    future_operation = batch.labels["future_operation"]
    future_human = batch.labels["future_human"]
    return {
        "progress_gain": future_operation[:, -1, :, 4].sum(axis=1) - current_operation[:, :, 4].sum(axis=1),
        "fatigue_mean": future_human[..., 15].mean(axis=(1, 2)),
        "fatigue_peak": future_human[..., 15].max(axis=(1, 2)),
    }


def outcome_matrix(batch) -> np.ndarray:
    values = rollout_outcomes(batch)
    return np.stack([values[k] for k in OUTCOMES], -1)
