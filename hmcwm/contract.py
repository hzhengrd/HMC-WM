"""Tensor layout of HMC-Bench: shop size, horizon and the array fields of every sample."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np


HISTORY: Final = 6
HORIZON: Final = 6
NUM_HUMANS: Final = 5
NUM_AGVS: Final = 2
NUM_MACHINES: Final = 7
NUM_GANTRIES: Final = 2
NUM_OPERATIONS: Final = 60


INPUT_KEYS: Final = (
    "human_observation",
    "agv_history",
    "machine_history",
    "gantry_history",
    "operation_history",
    "plan_human_action",
    "plan_human_operation",
    "plan_agv_action",
    "plan_agv_operation",
    "plan_defer",
    "plan_operation_dispatch",
    "static_human_capacity",
)

LABEL_KEYS: Final = (
    "future_human",
    "future_agv",
    "future_machine",
    "future_gantry",
    "future_operation",
)

METADATA_KEYS: Final = (
    "family_id",
    "branch_id",
    "candidate_id",
    "replication_id",
    "mechanism_id",
)

ALL_KEYS: Final = INPUT_KEYS + LABEL_KEYS + METADATA_KEYS

TEST_SPLITS: Final = ("test_iid", "test_parameter_ood", "test_mechanism_ood", "test_sensor_ood")


@dataclass(frozen=True)
class FieldSpec:
    shape: tuple[int | None, ...]
    kind: str


FIELD_SPECS: Final = {
    "human_observation": FieldSpec((None, HISTORY, NUM_HUMANS, 23), "float"),
    "agv_history": FieldSpec((None, HISTORY, NUM_AGVS, 9), "float"),
    "machine_history": FieldSpec((None, HISTORY, NUM_MACHINES, 5), "float"),
    "gantry_history": FieldSpec((None, HISTORY, NUM_GANTRIES, 7), "float"),
    "operation_history": FieldSpec((None, HISTORY, NUM_OPERATIONS, 5), "float"),
    "plan_human_action": FieldSpec((None, HORIZON, NUM_HUMANS), "integer"),
    "plan_human_operation": FieldSpec((None, HORIZON, NUM_HUMANS), "integer"),
    "plan_agv_action": FieldSpec((None, HORIZON, NUM_AGVS), "integer"),
    "plan_agv_operation": FieldSpec((None, HORIZON, NUM_AGVS), "integer"),
    "plan_defer": FieldSpec((None, HORIZON, 1), "float"),
    "plan_operation_dispatch": FieldSpec((None, HORIZON, NUM_OPERATIONS), "float"),
    "static_human_capacity": FieldSpec((None, NUM_HUMANS), "float"),
    "future_human": FieldSpec((None, HORIZON, NUM_HUMANS, 17), "float"),
    "future_agv": FieldSpec((None, HORIZON, NUM_AGVS, 9), "float"),
    "future_machine": FieldSpec((None, HORIZON, NUM_MACHINES, 5), "float"),
    "future_gantry": FieldSpec((None, HORIZON, NUM_GANTRIES, 7), "float"),
    "future_operation": FieldSpec((None, HORIZON, NUM_OPERATIONS, 5), "float"),
    "family_id": FieldSpec((None,), "integer"),
    "branch_id": FieldSpec((None,), "integer"),
    "candidate_id": FieldSpec((None,), "integer"),
    "replication_id": FieldSpec((None,), "integer"),
    "mechanism_id": FieldSpec((None,), "integer"),
}


def validate_arrays(arrays: dict[str, np.ndarray], *, expected_samples: int | None = None) -> list[str]:

    errors: list[str] = []
    actual_keys = set(arrays)
    expected_keys = set(ALL_KEYS)
    if missing := sorted(expected_keys - actual_keys):
        errors.append(f"missing fields: {missing}")
    if unexpected := sorted(actual_keys - expected_keys):
        errors.append(f"unexpected fields: {unexpected}")
    if errors:
        return errors

    sample_counts = {int(value.shape[0]) for value in arrays.values() if value.ndim >= 1}
    if len(sample_counts) != 1:
        errors.append(f"inconsistent sample dimensions: {sorted(sample_counts)}")
        return errors
    samples = sample_counts.pop()
    if expected_samples is not None and samples != expected_samples:
        errors.append(f"expected {expected_samples} samples, got {samples}")

    for key, spec in FIELD_SPECS.items():
        value = arrays[key]
        expected_shape = (samples, *spec.shape[1:])
        if value.shape != expected_shape:
            errors.append(f"{key}: expected shape {expected_shape}, got {value.shape}")
        if spec.kind == "float" and not np.issubdtype(value.dtype, np.floating):
            errors.append(f"{key}: expected floating dtype, got {value.dtype}")
        if spec.kind == "integer" and not np.issubdtype(value.dtype, np.integer):
            errors.append(f"{key}: expected integer dtype, got {value.dtype}")
        if not np.isfinite(value).all():
            errors.append(f"{key}: contains NaN or Inf")
    return errors

