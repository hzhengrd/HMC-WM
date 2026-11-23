"""HMC-Bench data access: tensor splits, cross-fitting folds, replication views and native timing events."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F

from .contract import INPUT_KEYS, LABEL_KEYS, METADATA_KEYS, validate_arrays

SPLITS = ("train", "validation", "test_iid", "test_parameter_ood", "test_mechanism_ood", "test_sensor_ood")
ROWS_PER_TRAINING_FAMILY = 16


@dataclass(frozen=True)
class Batch:
    inputs: Mapping[str, np.ndarray]
    labels: Mapping[str, np.ndarray]
    metadata: Mapping[str, np.ndarray]
    split: str

    @property
    def samples(self) -> int:
        return int(next(iter(self.inputs.values())).shape[0])


def _read_only(arrays, keys):
    selected = {}
    for key in keys:
        value = arrays[key]
        value.setflags(write=False)
        selected[key] = value
    return MappingProxyType(selected)


def subset_batch(batch, indices):
    return replace(batch, **{
        field: {key: value[indices] for key, value in getattr(batch, field).items()}
        for field in ("inputs", "labels", "metadata")
    })


def load_split(path, split=None, *, labels=True):
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if labels:
        errors = validate_arrays(arrays)
        if errors:
            raise ValueError(f"{path}: " + "; ".join(errors))
    return Batch(inputs=_read_only(arrays, INPUT_KEYS),
                 labels=_read_only(arrays, LABEL_KEYS) if labels else MappingProxyType({}),
                 metadata=_read_only(arrays, METADATA_KEYS), split=split or path.stem)


class Repository:
    """The released HMC-Bench directory: tensors/<split>.npz and family_table.json."""

    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        table = json.loads((self.root/"family_table.json").read_text(encoding="utf-8"))
        self.families = {int(k): v for k, v in table["families"].items()}

    def load(self, split):
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        return load_split(self.root/"tensors"/f"{split}.npz", split)

    def fold_family_ids(self, fold):
        train = {f: v for f, v in self.families.items() if v["split"] == "train"}
        held_out = sorted(f for f, v in train.items() if v["fold"] == int(fold))
        fitted = sorted(f for f, v in train.items() if v["fold"] != int(fold))
        return fitted, held_out

    def fold_partition(self, train, fold):
        """Fold f fits on every training family outside fold f; families with fold -1 are fitted in every fold."""
        fitted, held_out = self.fold_family_ids(fold)
        family = train.metadata["family_id"]
        return (subset_batch(train, np.flatnonzero(np.isin(family, fitted))),
                subset_batch(train, np.flatnonzero(np.isin(family, held_out))))

    def cross_fitting_pool(self, train):
        pool = [f for f, v in self.families.items() if v["split"] == "train" and v["fold"] >= 0]
        return subset_batch(train, np.flatnonzero(np.isin(train.metadata["family_id"], pool)))


def _stable_offset(family_id, seed, modulo):
    digest = hashlib.sha256(f"{int(seed)}|{int(family_id)}".encode()).hexdigest()
    return int(digest[:8], 16) % modulo


def replication_view_rows(batch, epoch, seed, *, rotate=True):
    """Rows keeping two replications per family, rotating through families that have more than two."""
    family, rep = batch.metadata["family_id"], batch.metadata["replication_id"]
    keep = np.zeros(batch.samples, dtype=bool)
    for fid in np.unique(family):
        mask = family == fid
        reps = np.unique(rep[mask])
        if len(reps) == 2:
            keep |= mask
            continue
        if len(reps) % 2:
            raise ValueError(f"family {fid} has an odd replication count {len(reps)}")
        step = int(epoch) if rotate else 0
        start = (_stable_offset(fid, seed, len(reps)) + 2*step) % len(reps)
        chosen = {reps[start], reps[(start+1) % len(reps)]}
        keep |= mask & np.isin(rep, list(chosen))
    rows = np.flatnonzero(keep)
    counts = np.unique(family[rows], return_counts=True)[1]
    if not np.all(counts == ROWS_PER_TRAINING_FAMILY):
        raise ValueError(f"replication view is not {ROWS_PER_TRAINING_FAMILY} rows per family")
    return rows


def replication_view(batch, epoch, seed, *, rotate=True):
    rows = replication_view_rows(batch, epoch, seed, rotate=rotate)
    return subset_batch(batch, rows), rows


def canonical_view(batch):
    return replication_view(batch, 0, 0, rotate=False)


def _candidate_groups(batch):
    family, candidate = batch.metadata["family_id"], batch.metadata["candidate_id"]
    for fid in np.unique(family):
        fmask = family == fid
        for cid in np.unique(candidate[fmask]):
            yield fmask & (candidate == cid)


def full_replication_effect_targets(batch, preprocessor, target_fn):
    """Per-row candidate mean of target_fn over all replications of the candidate."""
    from .tensors import model_tensors
    x, y = model_tensors(batch, np.arange(batch.samples), "cpu", preprocessor=preprocessor)
    with torch.no_grad():
        per_row = target_fn(y, x).double().numpy()
    out = np.empty_like(per_row)
    for mask in _candidate_groups(batch):
        out[mask] = per_row[mask].mean(0)
    return out.astype(np.float32)


def full_replication_outcome_std(batch, preprocessor):
    """Per-row replication SD of the candidate's outcomes and a mask of candidates with more than two replications."""
    from .stochastic import consequence_samples
    from .tensors import model_tensors
    x, y = model_tensors(batch, np.arange(batch.samples), "cpu", preprocessor=preprocessor)
    with torch.no_grad():
        truth = consequence_samples({
            "human_bounded_mean": y["future_human"][..., 14:17].unsqueeze(0),
            "operation_progress_mean": y["future_operation"][..., 4:5].unsqueeze(0),
        }, x).squeeze(0).double().numpy()
    std = np.zeros_like(truth)
    precise = np.zeros(batch.samples, dtype=bool)
    for mask in _candidate_groups(batch):
        std[mask] = truth[mask].std(0, ddof=1)
        precise[mask] = mask.sum() > 2
    return std.astype(np.float32), precise


class NativeTimingEvents:
    """Per-subtask efficiency events of the training families, used as auxiliary supervision of the fatigue path."""

    FIELDS = ("family_id", "candidate_id", "replication_id", "slot_index", "human_index",
              "native_target_ticks", "adjusted_target_ticks", "efficiency")

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in self.FIELDS}
        self._targets = {}
        for i in range(len(arrays["family_id"])):
            key = tuple(int(arrays[name][i]) for name in
                        ("family_id", "candidate_id", "replication_id", "slot_index", "human_index"))
            native = float(arrays["native_target_ticks"][i])
            total = self._targets.setdefault(key, [0., 0., 0., 0.])
            total[0] += native
            total[1] += float(arrays["adjusted_target_ticks"][i])
            total[2] += native*float(arrays["efficiency"][i])
            total[3] += native

    def targets(self, batch, indices, device):
        """Physiological efficiency, realized service multiplier and support mask, each [rows, 6, 5, 1]."""
        indices = np.asarray(indices)
        physiological = np.ones((len(indices), 6, 5, 1), dtype=np.float32)
        realized_service = np.ones_like(physiological)
        mask = np.zeros_like(physiological, dtype=bool)
        for row, source_index in enumerate(indices):
            metadata = tuple(int(batch.metadata[name][source_index]) for name in
                             ("family_id", "candidate_id", "replication_id"))
            for slot in range(6):
                for human in range(5):
                    value = self._targets.get((*metadata, slot, human))
                    if value is None:
                        continue
                    native, adjusted, weighted_efficiency, efficiency_weight = value
                    physiological[row, slot, human, 0] = np.clip(
                        weighted_efficiency/max(efficiency_weight, 1e-6), .01, 1.)
                    realized_service[row, slot, human, 0] = np.clip(
                        native/max(adjusted, 1e-6), .01, 1.)
                    mask[row, slot, human, 0] = True
        return (torch.as_tensor(physiological, device=device),
                torch.as_tensor(realized_service, device=device),
                torch.as_tensor(mask, device=device))


def native_timing_loss(prediction, physiological_eta, realized_service_eta, mask, *, high_fatigue_multiplier=4.):
    if not mask.any():
        return prediction["human_bounded_mean"].sum()*0
    observed = prediction["latent_physiological_eta"].clamp(1e-4, 1.)
    target_eta = physiological_eta[mask]
    weight = 1. + float(high_fatigue_multiplier)*(1.-target_eta)
    observation_error = F.huber_loss(torch.log(observed[mask]), torch.log(target_eta), delta=.25, reduction="none")
    service = prediction["latent_realized_service_eta"].clamp(1e-4, 1.)
    service_error = F.huber_loss(torch.log(service[mask]), torch.log(realized_service_eta[mask]),
                                 delta=.25, reduction="none")
    return (weight*observation_error).sum()/weight.sum() + (weight*service_error).sum()/weight.sum()
