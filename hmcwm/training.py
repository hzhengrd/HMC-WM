"""Training utilities: family-complete mini-batches, seeding and stochastic weight averaging."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def family_batches(batch, families_per_batch, *, shuffle, seed):
    """Row indices of mini-batches that always hold complete decision states (8 candidates x 2 replications)."""
    family_ids = np.unique(batch.metadata["family_id"])
    if shuffle:
        family_ids = family_ids.copy()
        np.random.default_rng(seed).shuffle(family_ids)
    for start in range(0, family_ids.size, families_per_batch):
        selected = family_ids[start:start + families_per_batch]
        indices = np.flatnonzero(np.isin(batch.metadata["family_id"], selected))
        if indices.size != 16 * selected.size:
            raise ValueError(f"expected {16 * selected.size} rows in a family batch, got {indices.size}")
        yield indices


def deterministic_setup(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


class WeightAverage:
    """Running mean of the model weights over the last epochs (SWA)."""

    def __init__(self):
        self.state, self.count = None, 0

    def update(self, model):
        state = model.state_dict()
        if self.state is None:
            self.state = {k: v.detach().cpu().clone() for k, v in state.items()}
        else:
            for key, value in state.items():
                self.state[key].add_((value.detach().cpu()-self.state[key])/(self.count+1))
        self.count += 1
