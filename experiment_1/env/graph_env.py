"""Garbage Truck on a road graph (OpenStreetMap). Same task as the grid environment.

The truck stands on a node (intersection). An action picks one of the roads that leave the
node (slot order: by bearing, clockwise from north). A move costs the road length in metres.
Garbage lies on nodes and is collected when the truck enters the node. The episode ends when
the truck is back on the `end` node (success) or when no road fits in the remaining budget.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import GraphConfig
from env.garbage_env import IllegalActionError
from env.osm import RoadGraph, fetch_osm, load_road_graph

PER_SLOT = 5  # features per action slot


class GraphTruckEnv(gym.Env[np.ndarray, int]):
    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}  # pyright: ignore[reportIncompatibleVariableOverride]

    def __init__(self, config: GraphConfig | None = None, root: Path | None = None):
        super().__init__()
        self.cfg = config or GraphConfig()
        self.cfg.validate()
        path = (root or Path(__file__).resolve().parent.parent) / self.cfg.osm_file
        if not path.exists():
            fetch_osm(self.cfg.bbox, path)
        self.g: RoadGraph = load_road_graph(str(path))
        self.start = self.g.nearest_node(*self.cfg.start_latlon)
        end_ll = self.cfg.end_latlon or self.cfg.start_latlon
        self.end = self.g.nearest_node(*end_ll)
        self.k = self.g.max_degree
        self.n_actions = self.k
        self.mask_slice = slice(0, self.k)
        self.obs_dim = self.k * (1 + PER_SLOT) + 5 + self.cfg.n_nearest
        self.observation_space = spaces.Box(-1.0, 1.0, (self.obs_dim,), np.float32)
        self.action_space = spaces.Discrete(self.k)  # pyright: ignore[reportAttributeAccessIssue]
        self._nb = [np.array([v for v, _ in a], dtype=np.int64) for a in self.g.nbrs]
        self._len = [np.array([w for _, w in a], dtype=np.float64) for a in self.g.nbrs]
        d = self.g.dist
        need = d[self.start, self.end]
        if self.cfg.budget < need:
            raise ValueError(
                f"budget {self.cfg.budget} m is smaller than start->end ({need:.0f} m)"
            )
        self._garbage: set[int] = set()
        self.pos = self.start
        self.budget_left = self.cfg.budget
        self.collected = 0
        self.steps = 0
        self.ep_reward = 0.0
        self.done = True

    # ------------------------------------------------------------------ helpers
    def garbage_array(self) -> np.ndarray:
        return np.array(sorted(self._garbage), dtype=np.int64)

    def dist_to_end(self, node: int | None = None) -> float:
        return float(self.g.dist[self.pos if node is None else node, self.end])

    def must_return(self) -> bool:
        return self.budget_left <= self.dist_to_end() + 1e-6

    def _add_garbage(self) -> None:
        for _ in range(30):
            c = int(self.np_random.integers(self.g.n))
            if c not in self._garbage and c != self.pos and c != self.end:
                self._garbage.add(c)
                return

    def action_mask(self) -> np.ndarray:
        mask = np.zeros(self.k, dtype=bool)
        if self.done:
            return mask
        nb, ln = self._nb[self.pos], self._len[self.pos]
        ok = ln <= self.budget_left + 1e-6
        if self.cfg.safe_return:
            ok &= self.g.dist[nb, self.end] <= self.budget_left - ln + 1e-6
        mask[: len(nb)] = ok
        return mask

    def action_masks(self) -> np.ndarray:
        return self.action_mask()

    # ------------------------------------------------------------------ gym API
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._garbage = set()
        self.pos = self.start
        self.budget_left = self.cfg.budget
        self.collected = 0
        self.steps = 0
        self.ep_reward = 0.0
        self.done = False
        for _ in range(self.cfg.init_garbage):
            self._add_garbage()
        return self._obs(), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset()")
        a = int(action)
        if not 0 <= a < self.k or not self.action_mask()[a]:
            raise IllegalActionError(f"action {action} is illegal at node {self.pos}")
        rc = self.cfg.reward
        self.budget_left -= float(self._len[self.pos][a])
        self.pos = int(self._nb[self.pos][a])
        self.steps += 1
        reward = -rc.step_penalty
        if self.pos in self._garbage:
            self._garbage.discard(self.pos)
            self.collected += 1
            reward += rc.collect
        if (
            self.np_random.random() < self.cfg.spawn_prob
            and len(self._garbage) < self.cfg.max_garbage
        ):
            self._add_garbage()
        returned = self.pos == self.end
        if returned:
            reward += rc.return_bonus
        self.done = returned
        if not returned:
            ln = self._len[self.pos]
            self.done = not bool((ln <= self.budget_left + 1e-6).any())  # no road fits
        self.ep_reward += reward
        info = self._info()
        if self.done:
            info.update(
                collected=self.collected,
                returned=returned,
                episode_reward=self.ep_reward,
                episode_steps=self.steps,
            )
        return self._obs(), float(reward), self.done, False, info

    def _info(self) -> dict[str, Any]:
        return {"action_mask": self.action_mask(), "budget_left": self.budget_left}

    # -------------------------------------------------------------- observation
    def _obs(self) -> np.ndarray:
        """Fixed-size vector. Layout: action mask (K), then 5 features for each of the K
        slots (road length / B, distance to `end` after the move / B, garbage on the next
        node, distance to the nearest garbage after the move / B, garbage within `radius`
        of the next node / 8), then budget / B, distance to `end` / B, slack / B,
        must-return flag, garbage fill ratio, and distances to the k nearest garbage / B."""
        b = self.cfg.budget
        k = self.k
        d = self.g.dist
        out = np.zeros(self.obs_dim, np.float32)
        mask = self.action_mask()
        out[:k] = mask
        gar = self.garbage_array()
        nb, ln = self._nb[self.pos], self._len[self.pos]
        slots = np.zeros((k, PER_SLOT), np.float32)
        if len(nb):
            slots[: len(nb), 0] = ln / b
            slots[: len(nb), 1] = d[nb, self.end] / b
            if len(gar):
                dg = d[np.ix_(nb, gar)]
                slots[: len(nb), 2] = np.isin(nb, gar)
                slots[: len(nb), 3] = dg.min(axis=1) / b
                slots[: len(nb), 4] = np.minimum((dg <= self.cfg.radius).sum(axis=1) / 8.0, 1.0)
            else:
                slots[: len(nb), 3] = 1.0
        out[k : k * (1 + PER_SLOT)] = slots.ravel()
        j = k * (1 + PER_SLOT)
        d_end = self.dist_to_end()
        out[j : j + 5] = [
            self.budget_left / b,
            d_end / b,
            (self.budget_left - d_end) / b,
            float(self.must_return()),
            len(self._garbage) / max(1, self.cfg.max_garbage),
        ]
        if len(gar):
            near = np.sort(d[self.pos, gar])[: self.cfg.n_nearest] / b
            out[j + 5 : j + 5 + len(near)] = near
        return np.clip(out, -1.0, 1.0).astype(np.float32)
