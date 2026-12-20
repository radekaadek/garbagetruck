"""Tabular Q-learning and SARSA on a small board with an abstract state.

State = (x, y, budget left, vector to the nearest reachable garbage clipped to +-3).
The full state (a garbage bitmap) is far too large for a table, so the table sees
only the nearest reachable garbage. The state space is small for boards up to ~6x6.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from agents.baselines import feasible_garbage
from agents.common import EpisodeLog, seed_everything
from config import EnvConfig
from env import GarbageTruckEnv

CLIP = 3


def state_key(env: GarbageTruckEnv) -> tuple[int, ...]:
    g, d = feasible_garbage(env)
    if len(g) == 0:
        rel = (CLIP + 1, CLIP + 1)
    else:
        i = int(np.argmin(d))
        rel = (
            int(np.clip(g[i, 0] - env.pos[0], -CLIP, CLIP)),
            int(np.clip(g[i, 1] - env.pos[1], -CLIP, CLIP)),
        )
    return (env.pos[0], env.pos[1], env.budget_left, *rel)


class TabularPolicy:
    def __init__(self, q: dict[tuple[int, ...], np.ndarray]):
        self.q = q

    def act(self, env: GarbageTruckEnv, obs: np.ndarray, mask: np.ndarray) -> int:
        q = self.q.get(state_key(env))
        if q is None:
            return int(np.flatnonzero(mask)[0])
        return int(np.argmax(np.where(mask, q, -np.inf)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.q, f)

    @classmethod
    def load(cls, path: Path) -> TabularPolicy:
        with open(path, "rb") as f:
            return cls(pickle.load(f))


def train_tabular(
    cfg: EnvConfig,
    steps: int,
    seed: int,
    log: EpisodeLog,
    sarsa: bool,
    alpha: float = 0.1,
    gamma: float = 0.99,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
) -> TabularPolicy:
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = GarbageTruckEnv(cfg)
    q: dict[tuple[int, ...], np.ndarray] = {}

    def qs(k: tuple[int, ...]) -> np.ndarray:
        if k not in q:
            q[k] = np.zeros(4)
        return q[k]

    def pick(k: tuple[int, ...], mask: np.ndarray, eps: float) -> int:
        if rng.random() < eps:
            return int(rng.choice(np.flatnonzero(mask)))
        vals = np.where(mask, qs(k), -np.inf)
        best = np.flatnonzero(vals == vals.max())
        return int(rng.choice(best))

    _, _ = env.reset(seed=seed)
    k = state_key(env)
    mask = env.action_mask()
    eps = eps_start
    a = pick(k, mask, eps)
    for t in range(1, steps + 1):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * t / (0.5 * steps))
        _, r, done, _, info = env.step(a)
        if done:
            target = r
            qs(k)[a] += alpha * (target - qs(k)[a])
            log.log(t, info)
            env.reset()
            k = state_key(env)
            mask = env.action_mask()
            a = pick(k, mask, eps)
            continue
        k2 = state_key(env)
        mask2 = env.action_mask()
        a2 = pick(k2, mask2, eps)
        if sarsa:
            nxt = qs(k2)[a2]
        else:
            nxt = float(np.where(mask2, qs(k2), -np.inf).max())
        qs(k)[a] += alpha * (r + gamma * nxt - qs(k)[a])
        k, mask, a = k2, mask2, a2
    return TabularPolicy(q)
