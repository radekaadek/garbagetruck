"""All parameters of the project live in this file."""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class RewardConfig:
    collect: float = 1.0  # reward for each collected piece of garbage
    return_bonus: float = 10.0  # reward for reaching `end` within the budget
    step_penalty: float = 0.0  # optional small penalty for each step (use a positive number)
    shaping: float = 0.0  # potential-based shaping coefficient (0 = off)
    shaping_gamma: float = 0.99  # discount that the shaping term assumes


@dataclass(frozen=True)
class EnvConfig:
    size: tuple[int, int] = (100, 100)  # (N, M): number of columns x and rows y
    start: tuple[int, int] | None = None  # None = centre of the board
    end: tuple[int, int] | None = None  # None = same as start
    budget: int = 400  # step budget B
    init_garbage: int = 50  # garbage on the board at the start
    spawn_prob: float = 0.05  # chance that one new piece appears in each step
    max_garbage: int = 100  # maximum number of pieces on the board
    safe_return: bool = False  # mask out moves that make the return impossible
    window_radius: int = 5  # local window is (2r+1) x (2r+1)
    n_nearest: int = 3  # number of nearest garbage vectors in the observation
    # Clustered garbage: `hotspots` > 0 makes `hotspot_frac` of new garbage appear around
    # random centres (re-drawn in each episode). The rest is uniform "bait" on the whole board.
    hotspots: int = 0
    hotspot_frac: float = 0.7
    hotspot_sigma: float = 2.0
    # Fixed centres (the same in every episode) and their relative spawn rates. None = random
    # centres with equal rates. `init_in_hotspots=False` scatters the starting garbage
    # uniformly, so the current map does not reveal where garbage will keep appearing.
    hotspot_centers: tuple[tuple[int, int], ...] | None = None
    hotspot_weights: tuple[float, ...] | None = None
    init_in_hotspots: bool = True
    # coarse_grid > 0 adds the truck position and a g x g garbage density map of the whole
    # board to the observation (the size of the vector does not depend on the board size).
    coarse_grid: int = 0
    reward: RewardConfig = field(default_factory=RewardConfig)

    def resolved_start(self) -> tuple[int, int]:
        if self.start is not None:
            return self.start
        return (self.size[0] // 2, self.size[1] // 2)

    def resolved_end(self) -> tuple[int, int]:
        return self.end if self.end is not None else self.resolved_start()

    def validate(self) -> None:
        n, m = self.size
        if n < 2 or m < 2:
            raise ValueError("board must be at least 2x2")
        for name, (x, y) in (("start", self.resolved_start()), ("end", self.resolved_end())):
            if not (0 <= x < n and 0 <= y < m):
                raise ValueError(f"{name}={(x, y)} is outside the {n}x{m} board")
        s, e = self.resolved_start(), self.resolved_end()
        need = abs(s[0] - e[0]) + abs(s[1] - e[1])
        if self.budget < max(need, 1):
            raise ValueError(f"budget {self.budget} is smaller than distance start->end ({need})")
        if self.hotspots < 0 or not 0.0 <= self.hotspot_frac <= 1.0 or self.hotspot_sigma <= 0:
            raise ValueError("invalid hotspot parameters")
        if self.hotspot_centers is not None:
            if len(self.hotspot_centers) != self.hotspots:
                raise ValueError("hotspot_centers must have `hotspots` entries")
            if any(not (0 <= x < n and 0 <= y < m) for x, y in self.hotspot_centers):
                raise ValueError("hotspot centre outside the board")
        if self.hotspot_weights is not None and (
            len(self.hotspot_weights) != self.hotspots or min(self.hotspot_weights) <= 0
        ):
            raise ValueError("hotspot_weights must be positive, one per hotspot")
        if self.coarse_grid < 0:
            raise ValueError("coarse_grid must be >= 0")
        if self.init_garbage > self.max_garbage:
            raise ValueError("init_garbage exceeds max_garbage")
        if self.init_garbage > n * m - 2:
            raise ValueError("too much garbage for this board")


@dataclass(frozen=True)
class GraphConfig:
    """Garbage truck on a road graph (OpenStreetMap). Budget and lengths are in metres."""

    osm_file: str = "osm/warsaw_center.json"
    bbox: tuple[float, float, float, float] = (52.2250, 20.9950, 52.2400, 21.0200)  # S, W, N, E
    start_latlon: tuple[float, float] = (52.2318, 21.0060)  # near the Palace of Culture
    end_latlon: tuple[float, float] | None = None  # None = same as start
    budget: float = 6000.0  # metres
    init_garbage: int = 40  # garbage on nodes at the start
    spawn_prob: float = 0.2  # chance that one new piece appears in each step
    max_garbage: int = 80
    safe_return: bool = False
    n_nearest: int = 3
    radius: float = 250.0  # metres, "garbage around a neighbour" feature
    reward: RewardConfig = field(default_factory=RewardConfig)

    def validate(self) -> None:
        if self.budget <= 0 or self.init_garbage > self.max_garbage:
            raise ValueError("invalid budget or garbage numbers")


GRAPH_SCENARIOS: dict[str, GraphConfig] = {"warsaw": GraphConfig()}

# Scenarios used in experiments. The ratio garbage/cells is similar between sizes.
SCENARIOS: dict[str, EnvConfig] = {
    "s5": EnvConfig(
        size=(5, 5), budget=14, init_garbage=4, spawn_prob=0.05, max_garbage=6, window_radius=2
    ),
    "s10": EnvConfig(size=(10, 10), budget=40, init_garbage=8, spawn_prob=0.08, max_garbage=15),
    "s20": EnvConfig(size=(20, 20), budget=80, init_garbage=20, spawn_prob=0.10, max_garbage=40),
    # Hard scenario: start in the bottom-right corner, clustered garbage, safe_return on.
    # Nearest-garbage greedy is lured by the bait near the base. Better plans go to a cluster.
    "s30": EnvConfig(
        size=(30, 30),
        start=(29, 29),
        budget=110,
        init_garbage=60,
        spawn_prob=0.15,
        max_garbage=100,
        safe_return=True,
        hotspots=3,
        hotspot_frac=0.85,
        hotspot_sigma=1.5,
        coarse_grid=5,
    ),
    # Renewable sources: garbage keeps appearing at three fixed places, one of them is much
    # richer. The starting garbage is uniform. Only an agent that learns the map can plan for it.
    "s30r": EnvConfig(
        size=(30, 30),
        start=(29, 29),
        budget=110,
        init_garbage=12,
        spawn_prob=0.6,
        max_garbage=60,
        safe_return=True,
        hotspots=3,
        hotspot_frac=0.95,
        hotspot_sigma=1.5,
        coarse_grid=5,
        hotspot_centers=((8, 8), (8, 21), (21, 8)),
        hotspot_weights=(0.6, 0.25, 0.15),
        init_in_hotspots=False,
    ),
    "s100": EnvConfig(
        size=(100, 100), budget=400, init_garbage=100, spawn_prob=0.20, max_garbage=200
    ),
}


def parse_size(text: str) -> int | str:
    """CLI helper: `20` is a board side, `30r` names the scenario `s30r`."""
    return int(text) if text.isdigit() else text


def make_config(
    size: int | str | None = None,
    budget: int | None = None,
    safe_return: bool | None = None,
    **overrides: object,
) -> EnvConfig:
    """Build a config for a square board. Garbage density follows the board area."""
    if size is None:
        base = EnvConfig()
    else:
        key = f"s{size}"
        if key in SCENARIOS:
            base = SCENARIOS[key]
        elif isinstance(size, str):
            raise KeyError(f"unknown scenario {key}")
        else:
            area = size * size
            base = EnvConfig(
                size=(size, size),
                budget=4 * size,
                init_garbage=max(2, area // 50),
                spawn_prob=min(0.3, 0.1 * area / 400),
                max_garbage=max(4, area // 25),
            )
    if budget is not None:
        base = replace(base, budget=budget)
    if safe_return is not None:
        base = replace(base, safe_return=safe_return)
    if overrides:
        base = replace(base, **overrides)  # type: ignore[arg-type]
    base.validate()
    return base


def make_any_config(
    size: int | str | None = None,
    budget: float | None = None,
    safe_return: bool | None = None,
) -> EnvConfig | GraphConfig:
    """Grid config for a number or a grid scenario name. Road graph config for `warsaw`."""
    if isinstance(size, str) and size in GRAPH_SCENARIOS:
        g = GRAPH_SCENARIOS[size]
        g = replace(g, budget=float(budget) if budget is not None else g.budget)
        if safe_return is not None:
            g = replace(g, safe_return=safe_return)
        g.validate()
        return g
    return make_config(size, None if budget is None else int(budget), safe_return)


@dataclass(frozen=True)
class TrainDefaults:
    """Default training length (environment steps) per algorithm on 10x10 / 20x20."""

    steps: dict[str, int] = field(
        default_factory=lambda: {
            "dqn": 400_000,
            "ddqn": 400_000,
            "dueling": 400_000,
            "reinforce": 600_000,
            "reinforce_baseline": 600_000,
            "a2c": 600_000,
            "ppo": 600_000,
            "qlearning": 300_000,
            "sarsa": 300_000,
        }
    )
