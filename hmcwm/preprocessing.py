"""Input standardization fitted on training families only; missing observations stay at zero."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

STANDARD_CHANNELS: dict[str, tuple[int, ...]] = {
    "human_observation": (0, 1, 14, 16),
    "agv_history": (0, 1, 5),
    "machine_history": (4,),
    "gantry_history": (0, 1),
    "static_human_capacity": (0, 1, 2, 3, 4),
}
SCHEMA = "hmcwm-input-preprocessor-v1"


@dataclass(frozen=True)
class InputPreprocessor:
    means: Mapping[str, np.ndarray]
    scales: Mapping[str, np.ndarray]
    channels: Mapping[str, tuple[int, ...]]

    @classmethod
    def fit_train_only(cls, batch) -> "InputPreprocessor":
        if batch.split != "train":
            raise PermissionError("input preprocessing may only be fit on train")
        means: dict[str, np.ndarray] = {}
        scales: dict[str, np.ndarray] = {}
        for key, channels in STANDARD_CHANNELS.items():
            value = batch.inputs[key].astype(np.float64)
            key_means: list[float] = []
            key_scales: list[float] = []
            for channel in channels:
                sample = value[..., channel]
                if key == "human_observation" and channel in (0, 1):
                    sample = sample[value[..., 2] > 0.5]
                elif key == "human_observation" and channel == 14:
                    sample = sample[value[..., 15] > 0.5]
                if sample.size == 0:
                    raise ValueError(f"no valid train values for {key}[...,{channel}]")
                scale = float(sample.std())
                key_means.append(float(sample.mean()))
                key_scales.append(scale if scale >= 1e-8 else 1.0)
            means[key] = np.asarray(key_means, dtype=np.float32)
            scales[key] = np.asarray(key_scales, dtype=np.float32)
        return cls(MappingProxyType(means), MappingProxyType(scales), MappingProxyType(dict(STANDARD_CHANNELS)))

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> "InputPreprocessor":
        if value.get("schema") != SCHEMA:
            raise ValueError("unexpected input preprocessor schema")
        fields = value["fields"]
        return cls(MappingProxyType({k: np.asarray(v["means"], dtype=np.float32) for k, v in fields.items()}),
                   MappingProxyType({k: np.asarray(v["scales"], dtype=np.float32) for k, v in fields.items()}),
                   MappingProxyType({k: tuple(int(c) for c in v["channels"]) for k, v in fields.items()}))

    def transform_array(self, key: str, value: np.ndarray) -> np.ndarray:
        if key not in self.channels:
            return value.copy()
        result = value.astype(np.float32, copy=True)
        for offset, channel in enumerate(self.channels[key]):
            result[..., channel] = (result[..., channel] - self.means[key][offset]) / self.scales[key][offset]
        if key == "human_observation":
            invalid_position = value[..., 2] <= 0.5
            result[..., 0] = np.where(invalid_position, 0.0, result[..., 0])
            result[..., 1] = np.where(invalid_position, 0.0, result[..., 1])
            result[..., 14] = np.where(value[..., 15] <= 0.5, 0.0, result[..., 14])
        return result

    def transform_inputs(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {key: self.transform_array(key, value) for key, value in inputs.items()}

    def to_json(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "fit_split": "train",
                "fields": {key: {"channels": list(self.channels[key]),
                                 "means": self.means[key].astype(float).tolist(),
                                 "scales": self.scales[key].astype(float).tolist()}
                           for key in self.channels}}
