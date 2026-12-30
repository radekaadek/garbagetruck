"""Garbage Truck: an Orienteering Problem on a grid (Gymnasium API).

The truck moves one cell per step (up, down, left, right). It collects the garbage
that lies on the cells it enters. The episode ends when the truck reaches `end`
(success) or when the step budget runs out (failure).
"""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import EnvConfig

# action index -> (dx, dy). Up means y - 1.
ACTIONS: tuple[tuple[int, int], ...] = ((0, -1), (0, 1), (-1, 0), (1, 0))
ACTION_NAMES = ("up", "down", "left", "right")
# Position of the action mask inside the observation vector (see `_obs`).
MASK_SLICE = slice(6, 10)


class IllegalActionError(ValueError):
    """Raised when `step()` gets an action that the action mask forbids."""


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class GarbageTruckEnv(gym.Env[np.ndarray, int]):
    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["ansi"]}  # pyright: ignore[reportIncompatibleVariableOverride]

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None):
        super().__init__()
        self.cfg = config or EnvConfig()
        self.cfg.validate()
        self.render_mode = render_mode
        self.n, self.m = self.cfg.size
        self.start = self.cfg.resolved_start()
        self.end = self.cfg.resolved_end()
        r = self.cfg.window_radius
        self._r = r
        self._win = (2 * r + 1) ** 2
        g = self.cfg.coarse_grid
        self._extra = (2 + g * g) if g > 0 else 0
        self.obs_dim = 2 + 1 + 1 + 1 + 1 + 4 + 1 + 2 * self.cfg.n_nearest + self._win + self._extra
        self._hot = np.empty((0, 2))
        self._hot_p = np.ones(0)
        self.observation_space = spaces.Box(-1.0, 1.0, (self.obs_dim,), np.float32)
        self.n_actions = 4
        self.mask_slice = MASK_SLICE
        self.action_space = spaces.Discrete(4)  # pyright: ignore[reportAttributeAccessIssue]
        # padded grid: 0 = empty, 1 = garbage, -1 = outside of the board
        self._grid = np.full((self.n + 2 * r, self.m + 2 * r), -1.0, np.float32)
        self._garbage: set[tuple[int, int]] = set()
        self.pos = self.start
        self.budget_left = self.cfg.budget
        self.collected = 0
        self.steps = 0
        self.ep_reward = 0.0
        self.done = True
        self._phi = 0.0

    # ------------------------------------------------------------------ helpers
    def _sample_cell(self, hot: bool = True) -> tuple[int, int]:
        cfg = self.cfg
        if hot and len(self._hot) and self.np_random.random() < cfg.hotspot_frac:
            ctr = self._hot[self.np_random.choice(len(self._hot), p=self._hot_p)]
            off = self.np_random.normal(0.0, cfg.hotspot_sigma, 2)
            x, y = round(ctr[0] + off[0]), round(ctr[1] + off[1])
            if 0 <= x < self.n and 0 <= y < self.m:
                return (x, y)
        return (int(self.np_random.integers(self.n)), int(self.np_random.integers(self.m)))

    def _free_cell(self, hot: bool = True) -> tuple[int, int] | None:
        for _ in range(30):
            c = self._sample_cell(hot)
            if c not in self._garbage and c != self.pos and c != self.end:
                return c
        return None

    def _add_garbage(self, hot: bool = True) -> None:
        c = self._free_cell(hot)
        if c is not None:
            self._garbage.add(c)
            self._grid[c[0] + self._r, c[1] + self._r] = 1.0

    def _add_garbage_at(self, c: tuple[int, int]) -> None:
        """Place garbage on a given cell (used by tests)."""
        self._garbage.add(c)
        self._grid[c[0] + self._r, c[1] + self._r] = 1.0

    def _remove_garbage(self, c: tuple[int, int]) -> None:
        self._garbage.discard(c)
        self._grid[c[0] + self._r, c[1] + self._r] = 0.0

    def garbage_array(self) -> np.ndarray:
        """Garbage coordinates as an int array of shape (k, 2)."""
        if not self._garbage:
            return np.empty((0, 2), np.int64)
        return np.array(sorted(self._garbage), dtype=np.int64)

    def dist_to_end(self, pos: tuple[int, int] | None = None) -> int:
        return manhattan(pos or self.pos, self.end)

    def action_mask(self) -> np.ndarray:
        """Boolean mask of legal actions in the current state."""
        mask = np.zeros(4, dtype=bool)
        if self.done:
            return mask
        x, y = self.pos
        for a, (dx, dy) in enumerate(ACTIONS):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < self.n and 0 <= ny < self.m):
                continue
            if self.cfg.safe_return and manhattan((nx, ny), self.end) > self.budget_left - 1:
                continue
            mask[a] = True
        return mask

    def action_masks(self) -> np.ndarray:  # name that sb3-contrib looks for
        return self.action_mask()

    def must_return(self) -> bool:
        """True when the remaining budget equals the distance to `end`."""
        return self.budget_left <= self.dist_to_end()

    def _potential(self) -> float:
        k = self.cfg.reward.shaping
        if k == 0.0 or self.done:
            return 0.0
        g = self.garbage_array()
        target_d = self.dist_to_end()
        if len(g):
            d_t = np.abs(g[:, 0] - self.pos[0]) + np.abs(g[:, 1] - self.pos[1])
            d_e = np.abs(g[:, 0] - self.end[0]) + np.abs(g[:, 1] - self.end[1])
            ok = d_t + d_e <= self.budget_left
            if ok.any():
                target_d = int(d_t[ok].min())
        return -k * float(target_d)

    # ------------------------------------------------------------------ gym API
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        r = self._r
        self._grid[:] = -1.0
        self._grid[r : r + self.n, r : r + self.m] = 0.0
        self._garbage = set()
        self.pos = self.start
        self.budget_left = self.cfg.budget
        self.collected = 0
        self.steps = 0
        self.ep_reward = 0.0
        self.done = False
        self._hot_p = np.ones(0)
        self._hot = np.column_stack(
            [
                self.np_random.integers(self.n, size=self.cfg.hotspots),
                self.np_random.integers(self.m, size=self.cfg.hotspots),
            ]
        )
        if self.cfg.hotspot_centers is not None:
            self._hot = np.array(self.cfg.hotspot_centers, dtype=np.int64).reshape(-1, 2)
        w = np.array(self.cfg.hotspot_weights or np.ones(len(self._hot)), dtype=float)
        self._hot_p = w / w.sum() if len(w) else w
        for _ in range(self.cfg.init_garbage):
            self._add_garbage(hot=self.cfg.init_in_hotspots)
        self._phi = self._potential()
        return self._obs(), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset()")
        a = int(action)
        if not 0 <= a < 4:
            raise IllegalActionError(f"action {action} is not in 0..3")
        if not self.action_mask()[a]:
            raise IllegalActionError(
                f"action {ACTION_NAMES[a]} is illegal at {self.pos} "
                f"(budget left {self.budget_left}, safe_return={self.cfg.safe_return})"
            )
        rc = self.cfg.reward
        dx, dy = ACTIONS[a]
        self.pos = (self.pos[0] + dx, self.pos[1] + dy)
        self.budget_left -= 1
        self.steps += 1
        reward = -rc.step_penalty
        if self.pos in self._garbage:
            self._remove_garbage(self.pos)
            self.collected += 1
            reward += rc.collect
        if self.np_random.random() < self.cfg.spawn_prob and (
            len(self._garbage) < self.cfg.max_garbage
        ):
            self._add_garbage()
        returned = self.pos == self.end
        if returned:
            reward += rc.return_bonus
        self.done = returned or self.budget_left <= 0
        new_phi = self._potential()
        reward += rc.shaping_gamma * new_phi - self._phi
        self._phi = new_phi
        self.ep_reward += reward
        info = self._info()
        if self.done:
            info.update(
                collected=self.collected,
                returned=returned,
                episode_reward=self.ep_reward,
                episode_steps=self.steps,
            )
        # Budget is part of the observation, so running out of it is a true terminal state.
        return self._obs(), float(reward), self.done, False, info

    def _info(self) -> dict[str, Any]:
        return {"action_mask": self.action_mask(), "budget_left": self.budget_left}

    # -------------------------------------------------------------- observation
    def _obs(self) -> np.ndarray:
        """Fixed-size observation. Its size does not depend on the board size.

        Layout: vector to `end` / B (2), budget fraction, distance to `end` / B, slack / B,
        must-return flag, action mask (4), garbage fill ratio, vectors to the k nearest
        garbage / B (2k), local window with garbage (1), empty (0) and walls (-1).
        """
        b = float(self.cfg.budget)
        x, y = self.pos
        d_end = self.dist_to_end()
        rel_end = ((self.end[0] - x) / b, (self.end[1] - y) / b)
        near = np.zeros(2 * self.cfg.n_nearest, np.float32)
        g = self.garbage_array()
        if len(g):
            rel = g - np.array([x, y])
            order = np.argsort(np.abs(rel).sum(axis=1), kind="stable")[: self.cfg.n_nearest]
            near[: 2 * len(order)] = (rel[order] / b).ravel()
        r = self._r
        window = self._grid[x : x + 2 * r + 1, y : y + 2 * r + 1].ravel()
        head = np.array(
            [
                *rel_end,
                self.budget_left / b,
                d_end / b,
                (self.budget_left - d_end) / b,
                float(self.must_return()),
                *self.action_mask().astype(np.float32),
                len(self._garbage) / max(1, self.cfg.max_garbage),
            ],
            np.float32,
        )
        parts = [head, near, window]
        if self._extra:
            parts.append(self._coarse_map())
        return np.clip(np.concatenate(parts), -1.0, 1.0).astype(np.float32)

    def _coarse_map(self) -> np.ndarray:
        g = self.cfg.coarse_grid
        grid = np.zeros((g, g), np.float32)
        for gx, gy in self._garbage:
            grid[gx * g // self.n, gy * g // self.m] += 1.0
        pos = np.array([self.pos[0] / self.n, self.pos[1] / self.m], np.float32)
        return np.concatenate([pos, np.minimum(grid.ravel() / 8.0, 1.0)])

    def render(self) -> str | None:
        if self.render_mode != "ansi":
            return None
        rows = []
        for yy in range(self.m):
            row = []
            for xx in range(self.n):
                c = (xx, yy)
                row.append(
                    "T"
                    if c == self.pos
                    else "E"
                    if c == self.end
                    else "*"
                    if c in self._garbage
                    else "."
                )
            rows.append("".join(row))
        return "\n".join(rows)
