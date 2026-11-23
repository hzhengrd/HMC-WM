"""NumPy-to-PyTorch conversion that keeps inputs, labels and grouping metadata apart."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import torch


def _convert(mapping: Mapping[str, np.ndarray], device: str):
    result = {}
    for key, value in mapping.items():
        tensor = torch.from_numpy(np.array(value, copy=True))
        result[key] = (tensor.long() if np.issubdtype(value.dtype, np.integer) else tensor.float()).to(device)
    return result


def model_tensors(batch, indices: Sequence[int], device: str, *, preprocessor=None):
    """Model inputs and labels of the selected rows; grouping metadata is never returned here."""
    inputs = {key: np.asarray(value[indices]) for key, value in batch.inputs.items()}
    if preprocessor is not None:
        inputs = preprocessor.transform_inputs(inputs)
    labels = {key: np.asarray(value[indices]) for key, value in batch.labels.items()}
    return _convert(inputs, device), _convert(labels, device)


def grouping_tensors(batch, indices: Sequence[int], device: str):
    return _convert({key: np.asarray(value[indices]) for key, value in batch.metadata.items()}, device)
