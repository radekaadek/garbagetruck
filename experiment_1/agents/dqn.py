"""DQN written from scratch, with optional Double DQN and Dueling heads."""

from __future__ import annotations

from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from agents.common import EpisodeLog, mask_from_obs, masked_logits, mlp, seed_everything
from config import EnvConfig, GraphConfig
from env import MASK_SLICE, make_env


class QNet(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 128, dueling: bool = False, n_actions: int = 4):
        super().__init__()
        self.dueling = dueling
        if dueling:
            self.body = mlp(obs_dim, hidden, hidden, layers=1)
            self.v = nn.Linear(hidden, 1)
            self.a = nn.Linear(hidden, n_actions)
        else:
            self.net = mlp(obs_dim, n_actions, hidden, layers=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.dueling:
            return self.net(x)
        z = F.relu(self.body(x))
        a = self.a(z)
        return self.v(z) + a - a.mean(dim=1, keepdim=True)


class DQNPolicy:
    def __init__(self, net: QNet, double: bool, dueling: bool, mask_slice: slice = MASK_SLICE):
        self.net, self.double, self.dueling = net, double, dueling
        self.mask_slice = mask_slice

    @torch.no_grad()
    def act(self, env: Any, obs: np.ndarray, mask: np.ndarray) -> int:
        q = self.net(torch.as_tensor(obs).unsqueeze(0))[0].numpy()
        return int(np.argmax(np.where(mask, q, -np.inf)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state": self.net.state_dict(),
                "obs_dim": self.net_obs_dim(),
                "double": self.double,
                "dueling": self.dueling,
                "n_actions": self.net_n_actions(),
                "mask": (self.mask_slice.start, self.mask_slice.stop),
            },
            path,
        )

    def net_n_actions(self) -> int:
        last = list(self.net.parameters())[-1]
        return int(last.shape[0])

    def net_obs_dim(self) -> int:
        first = next(self.net.parameters())
        return int(first.shape[1])

    @classmethod
    def load(cls, path: Path) -> DQNPolicy:
        d = torch.load(path, weights_only=True)
        net = QNet(d["obs_dim"], dueling=d["dueling"], n_actions=d.get("n_actions", 4))
        net.load_state_dict(d["state"])
        net.eval()
        m = d.get("mask", (MASK_SLICE.start, MASK_SLICE.stop))
        return cls(net, d["double"], d["dueling"], slice(*m))


class Replay:
    def __init__(self, cap: int, obs_dim: int):
        self.o = np.zeros((cap, obs_dim), np.float32)
        self.o2 = np.zeros((cap, obs_dim), np.float32)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32)
        self.cap, self.n, self.i = cap, 0, 0

    def add(self, o: np.ndarray, a: int, r: float, o2: np.ndarray, d: bool) -> None:
        j = self.i
        self.o[j], self.a[j], self.r[j], self.o2[j], self.d[j] = o, a, r, o2, d
        self.i = (j + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, bs: int, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
        idx = rng.integers(0, self.n, bs)
        return (
            torch.as_tensor(self.o[idx]),
            torch.as_tensor(self.a[idx]),
            torch.as_tensor(self.r[idx]),
            torch.as_tensor(self.o2[idx]),
            torch.as_tensor(self.d[idx]),
        )


def train_dqn(
    cfg: EnvConfig | GraphConfig,
    steps: int,
    seed: int,
    log: EpisodeLog,
    double: bool = False,
    dueling: bool = False,
    init: DQNPolicy | None = None,
    gamma: float = 0.99,
    lr: float = 5e-4,
    batch: int = 64,
    train_freq: int = 4,
    target_every: int = 1000,
    learning_starts: int = 2000,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    eps_frac: float = 0.4,
    snapshot: Callable[[int, DQNPolicy], None] | None = None,
    snapshot_steps: Collection[int] = (),
) -> DQNPolicy:
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env(cfg)
    msl: slice = env.mask_slice
    net = QNet(env.obs_dim, dueling=dueling, n_actions=env.n_actions)
    if init is not None:
        net.load_state_dict(init.net.state_dict())
        eps_start = 0.3  # shorter exploration when we start from a pre-trained net
    tgt = QNet(env.obs_dim, dueling=dueling, n_actions=env.n_actions)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    buf = Replay(min(steps, 100_000), env.obs_dim)
    obs, _ = env.reset(seed=seed)
    for t in range(1, steps + 1):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * t / (eps_frac * steps))
        mask = env.action_mask()
        if rng.random() < eps:
            a = int(rng.choice(np.flatnonzero(mask)))
        else:
            with torch.no_grad():
                q = net(torch.as_tensor(obs).unsqueeze(0))[0].numpy()
            a = int(np.argmax(np.where(mask, q, -np.inf)))
        obs2, r, done, _, info = env.step(a)
        buf.add(obs, a, r, obs2, done)
        if done:
            log.log(t, info)
            obs, _ = env.reset()
        else:
            obs = obs2
        if t >= learning_starts and t % train_freq == 0:
            o, ab, rb, o2, db = buf.sample(batch, rng)
            with torch.no_grad():
                m2 = mask_from_obs(o2, msl)
                if double:
                    best = masked_logits(net(o2), m2).argmax(dim=1, keepdim=True)
                    nq = tgt(o2).gather(1, best).squeeze(1)
                else:
                    nq = masked_logits(tgt(o2), m2).max(dim=1).values
                y = rb + gamma * (1.0 - db) * nq
            q = net(o).gather(1, ab.unsqueeze(1)).squeeze(1)
            loss = F.smooth_l1_loss(q, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
        if snapshot is not None and t in snapshot_steps:
            snapshot(t, DQNPolicy(net, double, dueling, msl))
        if t % target_every == 0:
            tgt.load_state_dict(net.state_dict())
    net.eval()
    return DQNPolicy(net, double, dueling, msl)
