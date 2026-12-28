from dataclasses import replace

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from config import EnvConfig, RewardConfig, make_config
from env import GarbageTruckEnv, IllegalActionError

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3


def small(**kw: object) -> EnvConfig:
    base = EnvConfig(
        size=(5, 5),
        start=(2, 2),
        budget=10,
        init_garbage=0,
        spawn_prob=0.0,
        max_garbage=5,
        window_radius=2,
    )
    return replace(base, **kw)  # type: ignore[arg-type]


def put_garbage(env: GarbageTruckEnv, cell: tuple[int, int]) -> None:
    env._add_garbage_at(cell)  # type: ignore[attr-defined]


def test_gym_checker() -> None:
    env = GarbageTruckEnv(make_config(size=10))
    check_env(env, skip_render_check=True)


def test_obs_size_independent_of_board() -> None:
    dims = {GarbageTruckEnv(make_config(size=s)).obs_dim for s in (10, 20, 100)}
    assert len(dims) == 1


def test_default_start_is_centre_and_end_equals_start() -> None:
    env = GarbageTruckEnv(EnvConfig())
    assert env.start == (50, 50) and env.end == env.start


def test_validation() -> None:
    with pytest.raises(ValueError):
        small(start=(7, 0)).validate()
    with pytest.raises(ValueError):
        small(end=(9, 9)).validate()
    with pytest.raises(ValueError):
        small(start=(0, 0), end=(4, 4), budget=7).validate()
    small(start=(0, 0), end=(4, 4), budget=8).validate()


def test_wall_masks_and_illegal_action_raises() -> None:
    env = GarbageTruckEnv(small(start=(0, 0), end=(0, 0)))
    env.reset(seed=0)
    assert list(env.action_mask()) == [False, True, False, True]
    with pytest.raises(IllegalActionError):
        env.step(UP)
    with pytest.raises(IllegalActionError):
        env.step(LEFT)


def test_collect_garbage_and_reward() -> None:
    cfg = small(reward=RewardConfig(collect=1.0, return_bonus=10.0))
    env = GarbageTruckEnv(cfg)
    env.reset(seed=0)
    put_garbage(env, (3, 2))
    _, r, term, _, _ = env.step(RIGHT)
    assert r == 1.0 and not term and env.collected == 1
    _, r, _, _, _ = env.step(LEFT)  # back to the same cell, which is now empty
    assert r == 10.0


def test_return_to_base_ends_episode_with_bonus() -> None:
    env = GarbageTruckEnv(small())
    env.reset(seed=0)
    env.step(RIGHT)
    _, r, term, trunc, info = env.step(LEFT)
    assert term and not trunc and r == 10.0 and info["returned"]
    with pytest.raises(RuntimeError):
        env.step(UP)


def test_budget_exhaustion_without_return() -> None:
    env = GarbageTruckEnv(small(budget=4))
    env.reset(seed=0)
    for a in (RIGHT, DOWN, RIGHT):
        _, _, term, _, _ = env.step(a)
        assert not term
    _, r, term, _, info = env.step(DOWN)
    assert term and not info["returned"] and r == 0.0


def test_separate_end_cell() -> None:
    env = GarbageTruckEnv(small(start=(0, 0), end=(2, 0), budget=6))
    env.reset(seed=0)
    env.step(RIGHT)
    _, r, term, _, info = env.step(RIGHT)
    assert term and info["returned"] and r == 10.0


def test_safe_return_mask() -> None:
    env = GarbageTruckEnv(small(budget=4, safe_return=True))
    env.reset(seed=0)
    env.step(RIGHT)  # dist 1, budget 3
    env.step(RIGHT)  # dist 2, budget 2 -> must go back
    mask = env.action_mask()
    assert list(mask) == [False, False, True, False]
    env.step(LEFT)
    env.step(LEFT)
    assert env.done


def test_safe_return_always_returns() -> None:
    cfg = make_config(size=10, safe_return=True)
    env = GarbageTruckEnv(cfg)
    rng = np.random.default_rng(0)
    for ep in range(20):
        env.reset(seed=ep)
        done = False
        info: dict = {}
        while not done:
            a = int(rng.choice(np.flatnonzero(env.action_mask())))
            _, _, done, _, info = env.step(a)
        assert info["returned"]


def test_spawn_and_max_garbage() -> None:
    env = GarbageTruckEnv(
        small(start=(0, 0), end=(4, 4), spawn_prob=1.0, max_garbage=3, budget=40)
    )
    env.reset(seed=1)
    assert len(env._garbage) == 0  # type: ignore[attr-defined]
    env.step(RIGHT)
    assert len(env._garbage) == 1  # type: ignore[attr-defined]
    for i in range(1, 20):
        env.step(RIGHT if i % 2 == 0 else LEFT)
    assert len(env._garbage) == 3  # type: ignore[attr-defined]


def test_return_on_last_budget_step_gives_bonus() -> None:
    env = GarbageTruckEnv(small(start=(0, 0), end=(2, 0), budget=4))
    env.reset(seed=0)
    for action in (DOWN, RIGHT, UP):
        _, r, term, _, _ = env.step(action)
        assert not term and r == 0.0
    _, r, term, _, info = env.step(RIGHT)
    assert term and info["returned"] and r == 10.0 and env.budget_left == 0


def test_step_penalty() -> None:
    cfg = small(reward=RewardConfig(collect=1.0, return_bonus=10.0, step_penalty=0.5))
    env = GarbageTruckEnv(cfg)
    env.reset(seed=0)
    _, r, _, _, _ = env.step(RIGHT)
    assert r == -0.5
    _, r, term, _, _ = env.step(LEFT)
    assert term and r == 9.5


def test_reproducible_with_seed() -> None:
    cfg = make_config(size=10)
    a, b = GarbageTruckEnv(cfg), GarbageTruckEnv(cfg)
    oa, _ = a.reset(seed=5)
    ob, _ = b.reset(seed=5)
    assert np.array_equal(oa, ob)
    for t in range(15):
        if a.done:
            break
        legal = np.flatnonzero(a.action_mask())
        act = int(legal[(t * 7) % len(legal)])
        oa, ra, *_ = a.step(act)
        ob, rb, *_ = b.step(act)
        assert np.array_equal(oa, ob) and ra == rb


def test_mask_slice_matches_observation() -> None:
    from env import MASK_SLICE

    env = GarbageTruckEnv(small(start=(0, 0), end=(0, 0)))
    obs, _ = env.reset(seed=0)
    assert list(obs[MASK_SLICE] > 0.5) == list(env.action_mask())


def test_hotspots_cluster_garbage_and_coarse_obs() -> None:
    cfg = replace(
        make_config(size=30),
        hotspots=2,
        hotspot_frac=1.0,
        hotspot_sigma=1.5,
        init_garbage=40,
        max_garbage=60,
    )
    env = GarbageTruckEnv(cfg)
    obs, _ = env.reset(seed=3)
    assert obs.shape == env.observation_space.shape
    g = env.garbage_array()
    # every piece lies close to one of the two centres
    d = np.abs(g[:, None, :] - env._hot[None]).sum(axis=2).min(axis=1)  # type: ignore[attr-defined]
    assert np.median(d) <= 4
    assert obs[-25:].max() > 0  # coarse map is not empty


def test_corner_scenario_is_valid() -> None:
    cfg = make_config(size=30)
    env = GarbageTruckEnv(cfg)
    assert env.start == (29, 29) == env.end and cfg.safe_return
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert list(env.action_mask()) == [True, False, True, False]  # corner: only up and left


def test_fixed_weighted_hotspots() -> None:
    cfg = make_config(size="30r")
    cfg2 = replace(cfg, init_garbage=0, spawn_prob=1.0, max_garbage=200, hotspot_frac=1.0)
    env = GarbageTruckEnv(cfg2)
    env.reset(seed=1)
    env.reset(seed=2)
    assert [tuple(c) for c in env._hot.tolist()] == [(8, 8), (8, 21), (21, 8)]  # type: ignore[attr-defined]
    assert abs(env._hot_p.sum() - 1.0) < 1e-9 and env._hot_p[0] > env._hot_p[1]  # type: ignore[attr-defined]


def test_uniform_initial_garbage_when_requested() -> None:
    cfg = replace(make_config(size="30r"), init_garbage=40)
    env = GarbageTruckEnv(cfg)
    env.reset(seed=0)
    g = env.garbage_array()
    near = np.abs(g[:, None, :] - env._hot[None]).sum(axis=2).min(axis=1) <= 4  # type: ignore[attr-defined]
    assert near.mean() < 0.9  # not concentrated at the hotspots
