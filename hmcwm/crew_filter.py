"""Crew-level posterior of PLUP, inferred from the observed fatigue-proxy history."""
import json
import math
from pathlib import Path

import numpy as np
import torch

CREW_PRIOR_SD = .25
GRID = np.linspace(-1.5, 1.5, 61)
SUBTASK, PROXY, VALID, VISIBLE = slice(5, 14), 14, 15, 3
STATE = slice(20, 23)


def features(human_observation):
    h = np.asarray(human_observation, dtype=np.float64)
    x = np.concatenate([h[..., SUBTASK], h[..., STATE], h[..., VISIBLE:VISIBLE+1], np.ones_like(h[..., :1])], -1)
    return x, h[..., PROXY], (h[..., VALID] > .5).astype(np.float64)


class CrewFilter(torch.nn.Module):
    """Kalman filter of the fatigue proxy with worker accumulation / recovery rates scaled by crew factors.

    ``loglik`` evaluates the proxy history of each decision state on a grid of log crew factors
    (theta_a, theta_r); ``posterior`` combines it with a N(0, tau^2) prior into grid probabilities.
    """

    def __init__(self, workers=5, nfeat=14):
        super().__init__()
        self.log_a = torch.nn.Parameter(torch.full((workers,), math.log(.05)))
        self.log_r = torch.nn.Parameter(torch.full((workers,), math.log(.05)))
        self.gate = torch.nn.Linear(nfeat, 1)
        self.log_q = torch.nn.Parameter(torch.tensor(math.log(.01)))
        self.log_v = torch.nn.Parameter(torch.tensor(math.log(.08)))
        self.m0 = torch.nn.Parameter(torch.tensor(.45))
        self.log_p0 = torch.nn.Parameter(torch.tensor(math.log(.15)))

    def loglik(self, x, y, mask, theta_a=None, theta_r=None):
        theta_a = torch.zeros(1, dtype=x.dtype) if theta_a is None else theta_a
        theta_r = torch.zeros(1, dtype=x.dtype) if theta_r is None else theta_r
        g = theta_a.shape[0]
        u = torch.sigmoid(self.gate(x)).squeeze(-1)
        a = self.log_a.exp()[None, None, None] * theta_a.exp()[:, None, None, None]
        r = self.log_r.exp()[None, None, None] * theta_r.exp()[:, None, None, None]
        q2, v2 = (2*self.log_q).exp(), (2*self.log_v).exp()
        m = self.m0.expand(g, y.shape[0], y.shape[2]).clone()
        p = (2*self.log_p0).exp().expand_as(m).clone()
        ll = torch.zeros_like(m)
        for t in range(y.shape[1]):
            if t > 0:
                ut = u[None, :, t-1]
                d = torch.exp(-a[:, :, 0]*ut - r[:, :, 0]*(1-ut))
                c = torch.exp(-r[:, :, 0]*(1-ut)) * (1-torch.exp(-a[:, :, 0]*ut))
                m, p = d*m + c, d*d*p + q2
            mk = mask[None, :, t]
            s = p + v2
            innov = y[None, :, t] - m
            ll = ll + mk*(-.5*(torch.log(2*math.pi*s) + innov*innov/s))
            k = mk*p/s
            m, p = m + k*innov, (1-k)*p
        return ll

    def posterior(self, human_observation, tau=CREW_PRIOR_SD, grid=GRID):
        x, y, mask = (torch.as_tensor(v) for v in features(human_observation))
        ta, tr = np.meshgrid(grid, grid, indexing="ij")
        points = np.stack([ta.ravel(), tr.ravel()], -1)
        with torch.no_grad():
            ll = self.loglik(x, y, mask, torch.as_tensor(points[:, 0]), torch.as_tensor(points[:, 1])).sum(-1)
        logp = ll.numpy().T - .5*(points**2).sum(-1)[None]/tau**2
        logp -= logp.max(1, keepdims=True)
        prob = np.exp(logp); prob /= prob.sum(1, keepdims=True)
        return points, prob

    def to_json(self):
        return {k: v.detach().cpu().numpy().tolist() for k, v in self.state_dict().items()}

    @classmethod
    def from_json(cls, data):
        model = cls()
        model.load_state_dict({k: torch.as_tensor(np.asarray(v), dtype=torch.float64) for k, v in data.items()})
        return model.double()


def fit(human_observation, family_id, steps=1500, seed=0):
    _, first = np.unique(family_id, return_index=True)
    x, y, mask = (torch.as_tensor(v) for v in features(np.asarray(human_observation)[first]))
    torch.manual_seed(seed)
    model = CrewFilter(nfeat=x.shape[-1]).double()
    opt = torch.optim.Adam(model.parameters(), lr=.02)
    for step in range(steps):
        opt.zero_grad()
        loss = -model.loglik(x, y, mask).sum()/mask.sum()
        loss.backward()
        opt.step()
    return model, float(loss)


def save(model, path, info=None):
    Path(path).write_text(json.dumps({"state": model.to_json(), "grid": GRID.tolist(), **(info or {})}, indent=1))


def load(path):
    data = json.loads(Path(path).read_text())
    return CrewFilter.from_json(data["state"])
