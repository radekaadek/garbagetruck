"""Baselines without learning: random, greedy and an orienteering heuristic."""

from __future__ import annotations

from typing import Any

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


# ---- road graph versions ------------------------------------------------------------------
METRES_PER_STEP = 80.0  # typical road length, converts the radius of the heuristic to metres


def graph_feasible(env: Any) -> tuple[np.ndarray, np.ndarray]:
    """Garbage nodes that fit in the budget with the way home, and distances to them."""
    g = env.garbage_array()
    if len(g) == 0:
        return g, np.empty(0)
    d_t = env.g.dist[env.pos, g]
    d_e = env.g.dist[g, env.end]
    ok = d_t + d_e <= env.budget_left + 1e-6
    return g[ok], d_t[ok]


def graph_step_towards(env: Any, target: int, mask: np.ndarray) -> int:
    """Take the first road of the shortest path to `target`."""
    hop = int(env.g.nxt[target, env.pos])
    slots = np.flatnonzero(env._nb[env.pos] == hop)
    if len(slots) and mask[slots[0]]:
        return int(slots[0])
    return int(np.flatnonzero(mask)[0])


def graph_orienteering_target(env: Any, radius_m: float, weight: float) -> int | None:
    g, d = graph_feasible(env)
    if len(g) == 0:
        return None
    pair = env.g.dist[np.ix_(g, g)]
    cluster = ((pair <= radius_m).sum(axis=1) - 1).astype(float)
    return int(g[int(np.argmax((1.0 + weight * cluster) / np.maximum(d, 1.0)))])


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

    def act(self, env: Any, obs: np.ndarray, mask: np.ndarray) -> int:
        return int(self.rng.choice(np.flatnonzero(mask)))


class GreedyPolicy:
    """Go to the nearest garbage. Go home when no garbage fits in the remaining budget."""

    def act(self, env: Any, obs: np.ndarray, mask: np.ndarray) -> int:
        if hasattr(env, "g"):
            g, d = graph_feasible(env)
            if len(g) == 0:
                return graph_step_towards(env, env.end, mask)
            return graph_step_towards(env, int(g[int(np.argmin(d))]), mask)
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

    def act(self, env: Any, obs: np.ndarray, mask: np.ndarray) -> int:
        if hasattr(env, "g"):
            t = graph_orienteering_target(env, self.radius * METRES_PER_STEP, self.w)
            return graph_step_towards(env, env.end if t is None else t, mask)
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
