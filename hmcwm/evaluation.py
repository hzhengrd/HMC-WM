"""Prediction export, decision outcomes, candidate-level metrics, conformal widening and paired statistics."""
from __future__ import annotations

import numpy as np
import torch

from .tensors import model_tensors

QUANTILE_LEVELS = np.array([.05, .1, .25, .5, .75, .9, .95])
INTERVALS = ((.25, .75, "50"), (.1, .9, "80"), (.05, .95, "90"))


def prediction_arrays(model, batch, preprocessor, device, batch_size=64):
    """Deterministic (point) outputs of one member for every row, in dataset order."""
    model.eval()
    pieces = {}
    with torch.no_grad():
        for start in range(0, batch.samples, batch_size):
            x, _ = model_tensors(batch, np.arange(start, min(start+batch_size, batch.samples)),
                                 device, preprocessor=preprocessor)
            for name, value in model(x).items():
                if name.endswith("_features") or name == "latent_effect_mechanism_trace":
                    continue
                pieces.setdefault(name, []).append(value.cpu().numpy())
    return {k: np.concatenate(v) for k, v in pieces.items()}


def compact_outputs(prediction):
    """The point outputs that determine the decision outcomes; linear, so members can be averaged."""
    return {"fatigue_path": prediction["human_bounded_mean"][..., 1],
            "final_progress": prediction["operation_progress_mean"][:, -1, :, 0],
            "direct_effect_score": prediction["direct_effect_score"]}


def decision_outcomes(compact, batch):
    """Predicted (progress gain, mean fatigue, peak fatigue) used to compare candidates of one decision state.

    The mechanistic outcomes of the rollout plus the family-centred candidate-effect residual.
    """
    fatigue = np.asarray(compact["fatigue_path"], dtype=np.float64)
    base = np.stack([np.asarray(compact["final_progress"], dtype=np.float64).sum(-1)
                     - batch.inputs["operation_history"][:, -1, :, 4].sum(-1),
                     fatigue.mean((1, 2)), fatigue.max((1, 2))], -1)
    if compact.get("direct_effect_score") is None:
        return base
    score = np.asarray(compact["direct_effect_score"], dtype=np.float64)
    centered = np.empty_like(score)
    for fid in np.unique(batch.metadata["family_id"]):
        mask = batch.metadata["family_id"] == fid
        centered[mask] = score[mask] - score[mask].mean(0, keepdims=True)
    return base + centered


def _candidate_means(values, family, candidate, fid):
    mask = family == fid
    return np.stack([values[mask & (candidate == c)].mean(0) for c in np.unique(candidate[mask])])


def family_metrics(prediction, truth, family, candidate):
    """Per decision state: candidate-effect MAE over candidate pairs and selection regret, for each outcome.

    Effects are differences between candidate means. Regret of progress is the best true gain minus the true gain of
    the selected candidate; regret of a fatigue outcome is the true value of the selected candidate minus the best.
    Ties in the predicted utility are averaged.
    """
    out = {}
    for fid in np.unique(family):
        p = _candidate_means(prediction, family, candidate, fid)
        y = _candidate_means(truth, family, candidate, fid)
        pairs = np.triu_indices(len(y), 1)
        error = (p[:, None]-p[None])-(y[:, None]-y[None])
        regret = []
        for i in range(3):
            utility = p[:, i] if i == 0 else -p[:, i]
            selected = np.isclose(utility, utility.max(), rtol=0., atol=1e-8)
            regret.append(float(y[:, i].max()-y[selected, i].mean() if i == 0 else y[selected, i].mean()-y[:, i].min()))
        out[int(fid)] = {"effect_mae": np.abs(error[pairs]).mean(0), "regret": np.array(regret)}
    return out


def summarize_family_metrics(rows):
    return {"families": len(rows),
            "effect_mae": np.mean([r["effect_mae"] for r in rows.values()], 0).tolist(),
            "regret": np.mean([r["regret"] for r in rows.values()], 0).tolist(),
            "top1": float(np.mean([r["regret"][0] < 1e-9 for r in rows.values()]))}


def _mixture_quantiles(centres, sigma, probabilities, bins=8192):
    """Quantiles of (1/n) sum_i N(centres_i, sigma^2), from a fine histogram convolved with the Gaussian kernel."""
    from scipy.signal import fftconvolve
    lo, hi = float(centres.min())-7*sigma, float(centres.max())+7*sigma
    edges = np.linspace(lo, hi, bins+1)
    width = edges[1]-edges[0]
    counts, _ = np.histogram(centres, edges)
    half = int(np.ceil(7*sigma/width))
    offsets = np.arange(-half, half+1)*width
    kernel = np.exp(-.5*(offsets/sigma)**2)
    density = fftconvolve(counts.astype(np.float64), kernel/kernel.sum(), mode="same")
    cdf = np.concatenate([[0.], np.cumsum(np.clip(density, 0, None))])
    cdf /= cdf[-1]
    return np.interp(probabilities, cdf, edges)


def conformal_residuals(validation_draw_means, validation_truth):
    """Validation residuals of the ensemble mean; their SD per outcome is the widening scale."""
    return np.asarray(validation_truth, dtype=np.float64) - np.asarray(validation_draw_means, dtype=np.float64)


def widen(draws, residuals, levels_per_half=4096):
    """Predictive distribution of the ensemble: model draws convolved with N(0, sigma^2), sigma = SD of residuals.

    draws: [draws, rows, 3]. Each half of the draws is represented by ``levels_per_half`` equally spaced quantiles of
    its own widened mixture; the returned [2*levels_per_half, rows, 3] array is the equal mixture of both halves.
    """
    half = draws.shape[0]//2
    probabilities = (np.arange(levels_per_half)+.5)/levels_per_half
    sigma_bias = np.asarray(residuals, dtype=np.float64).std(0)
    out = np.empty((2*levels_per_half, draws.shape[1], draws.shape[-1]), dtype=np.float32)
    for outcome in range(draws.shape[-1]):
        sigma = float(max(sigma_bias[outcome], 1e-9))
        for row in range(draws.shape[1]):
            for part, (start, stop) in enumerate(((0, half), (half, 2*half))):
                out[part*levels_per_half:(part+1)*levels_per_half, row, outcome] = _mixture_quantiles(
                    draws[start:stop, row, outcome].astype(np.float64), sigma, probabilities)
    return out


def quantile_report(quantiles, truth, levels=QUANTILE_LEVELS):
    """Coverage and width of the central 50/80/90% intervals and the mean quantile (pinball) loss, per outcome.

    quantiles: [rows, 3, len(levels)].
    """
    levels = [float(v) for v in levels]
    report = {}
    for i, name in enumerate(("progress_gain", "fatigue_mean", "fatigue_peak")):
        q = quantiles[:, i]
        if not np.isfinite(q).all():
            continue
        entry = {}
        for lo, hi, label in INTERVALS:
            a, b = q[:, levels.index(lo)], q[:, levels.index(hi)]
            entry[f"coverage_{label}"] = float(np.mean((truth[:, i] >= a) & (truth[:, i] <= b)))
            entry[f"width_{label}"] = float(np.mean(b-a))
        err = truth[:, i, None]-q
        entry["quantile_loss"] = float(np.mean(np.maximum(np.array(levels)*err, (np.array(levels)-1)*err)))
        report[name] = entry
    return report


def stratified_bootstrap(delta, groups, *, draws=5000, seed=8491):
    """Mean and 95% interval of per-family differences, resampling families within strata."""
    delta = np.asarray(delta, dtype=np.float64)
    if delta.ndim == 1:
        delta = delta[:, None]
    rng = np.random.default_rng(seed)
    pieces = []
    for g in sorted(set(groups.tolist())):
        index = np.flatnonzero(groups == g)
        pieces.append(delta[index[rng.integers(0, len(index), size=(draws, len(index)))]].sum(1))
    sample = np.sum(pieces, axis=0)/len(delta)
    return {"mean": delta.mean(0).tolist(), "ci95": np.quantile(sample, [.025, .975], axis=0).T.tolist(),
            "families": int(len(delta))}


def bootstrap_p_value(delta, groups, *, draws=20000, seed=8491):
    """Two-sided stratified family-bootstrap p-value of a zero mean difference."""
    delta = np.asarray(delta, dtype=np.float64)
    rng = np.random.default_rng(seed)
    pieces = []
    for g in sorted(set(groups.tolist())):
        index = np.flatnonzero(groups == g)
        pieces.append(delta[index[rng.integers(0, len(index), size=(draws, len(index)))]].sum(1))
    sample = np.sum(pieces, axis=0)/len(delta)
    p = 2*min(np.mean(sample >= 0), np.mean(sample <= 0))
    return float(delta.mean()), max(float(p), 1/draws)


def holm(p_values):
    """Holm-adjusted p-values, in the input order."""
    p_values = np.asarray(p_values, dtype=np.float64)
    adjusted = np.empty_like(p_values)
    running, n = 0., len(p_values)
    for rank, i in enumerate(np.argsort(p_values)):
        running = max(running, min(1., (n-rank)*p_values[i]))
        adjusted[i] = running
    return adjusted
