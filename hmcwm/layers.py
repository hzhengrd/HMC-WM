"""Shared building blocks: MLP, the temporal entity encoder and the fixed resource-operation adjacency."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .contract import NUM_GANTRIES, NUM_MACHINES, NUM_OPERATIONS


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.net(value)


class TemporalEntityEncoder(nn.Module):
    """Encodes a [batch, 6, entities, features] history into one latent per entity."""

    def __init__(self, input_dim: int, entities: int, d_model: int, dropout: float):
        super().__init__()
        self.entities = entities
        self.input = MLP(input_dim, d_model, d_model, dropout)
        self.entity_embedding = nn.Embedding(entities, d_model)
        self.time_embedding = nn.Embedding(6, d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)

    def forward(self, value: Tensor) -> Tensor:
        batch, steps, entities, _ = value.shape
        if steps != 6 or entities != self.entities:
            raise ValueError(f"expected [B,6,{self.entities},F], got {tuple(value.shape)}")
        token = self.input(value)
        token = token + self.entity_embedding(torch.arange(entities, device=value.device))[None, None]
        token = token + self.time_embedding(torch.arange(steps, device=value.device))[None, :, None]
        sequence = token.transpose(1, 2).reshape(batch * entities, steps, -1)
        _, hidden = self.gru(sequence)
        return hidden[-1].reshape(batch, entities, -1)


PROCESSING_STAGE_MACHINES = {1: (3,), 3: (4,), 5: (5, 6), 7: (2,), 9: (0, 1), 11: (5, 6)}
LOGISTIC_STAGES = (0, 2, 4, 6, 8, 10)


def resource_adjacency() -> tuple[Tensor, Tensor]:
    """Fixed [resource, operation] eligibility of machines and gantries for the 5 batches x 12 route stages."""
    machine = torch.zeros(NUM_MACHINES, NUM_OPERATIONS, dtype=torch.float32)
    gantry = torch.zeros(NUM_GANTRIES, NUM_OPERATIONS, dtype=torch.float32)
    for batch in range(5):
        base = batch * 12
        for stage, rows in PROCESSING_STAGE_MACHINES.items():
            for row in rows:
                machine[row, base + stage] = 1.0
        for stage in LOGISTIC_STAGES:
            gantry[:, base + stage] = 1.0
    return machine, gantry
