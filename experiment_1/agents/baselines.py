"""Baselines without learning: random, greedy and an orienteering heuristic."""

from __future__ import annotations

import numpy as np

from env import ACTIONS, GarbageTruckEnv


def step_towards(env: GarbageTruckEnv, target: tuple[int, int], mask: np.ndarray) -> int:
    """Choose a legal action that gets closer to `target`. Prefer a step onto garbage."""
    x, y = env.pos
    tx, ty = target
    cands: list[tuple[float, int]] = []
    for a, (dx, dy) in enumerate(ACTIONS):
        if not mask[a]:
            continue
        closer = abs(tx - (x + dx)) + abs(ty - (y + dy)) < abs(tx - x) + abs(ty - y)
        if not closer:
            continue
        on_garbage = (x + dx, y + dy) in env._garbage
        axis_gap = abs(tx - x) if dx else abs(ty - y)  # prefer the axis with a larger gap
        cands.append((2.0 * on_garbage + axis_gap / 1000.0, a))
    if cands:
        return max(cands)[1]
    return int(np.flatnonzero(mask)[0])


def feasible_garbage(env: GarbageTruckEnv) -> tuple[np.ndarray, np.ndarray]:
    """Garbage that the truck can still reach and then return from, with distances."""
    g = env.garbage_array()
    if len(g) == 0:
        return g, np.empty(0, np.int64)
    d_t = np.abs(g[:, 0] - env.pos[0]) + np.abs(g[:, 1] - env.pos[1])
    d_e = np.abs(g[:, 0] - env.end[0]) + np.abs(g[:, 1] - env.end[1])
    ok = d_t + d_e <= env.budget_left
    return g[ok], d_t[ok]


class RandomPolicy:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, env: GarbageTruckEnv, obs: np.ndarray, mask: np.ndarray) -> int:
        return int(self.rng.choice(np.flatnonzero(mask)))


class GreedyPolicy:
    """Go to the nearest garbage. Go home when no garbage fits in the remaining budget."""

    def act(self, env: GarbageTruckEnv, obs: np.ndarray, mask: np.ndarray) -> int:
        g, d = feasible_garbage(env)
        if len(g) == 0:
            return step_towards(env, env.end, mask)
        i = int(np.argmin(d))
        return step_towards(env, (int(g[i, 0]), int(g[i, 1])), mask)


class OrienteeringPolicy:
    """Pick the feasible garbage with the best value per step, where value counts the
    garbage cluster around the target. Re-plan in every step."""

    def __init__(self, radius: int = 3, cluster_weight: float = 0.5):
        self.radius = radius
        self.w = cluster_weight

    def act(self, env: GarbageTruckEnv, obs: np.ndarray, mask: np.ndarray) -> int:
        g, d = feasible_garbage(env)
        if len(g) == 0:
            return step_towards(env, env.end, mask)
        pair = np.abs(g[:, None, :] - g[None, :, :]).sum(axis=2)
        cluster = ((pair <= self.radius).sum(axis=1) - 1).astype(float)
        score = (1.0 + self.w * cluster) / d
        i = int(np.argmax(score))
        return step_towards(env, (int(g[i, 0]), int(g[i, 1])), mask)


def make_baseline(name: str, seed: int = 0) -> RandomPolicy | GreedyPolicy | OrienteeringPolicy:
    """Baseline by name: random, greedy, orienteering, orienteering_wide."""
    if name == "random":
        return RandomPolicy(seed)
    if name == "greedy":
        return GreedyPolicy()
    if name == "orienteering":
        return OrienteeringPolicy()
    if name == "orienteering_wide":  # looks at larger clusters; better when garbage is clustered
        return OrienteeringPolicy(radius=8, cluster_weight=3.0)
    raise KeyError(name)
