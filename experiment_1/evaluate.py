"""Evaluate trained models and baselines on the same scenarios and seeds.

python evaluate.py --size 20 --budget 80            # table for all algorithms found
python evaluate.py --size 20 --budget 80 --render ppo --render-seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from agents import BASELINES, LEARNED, load_policy, model_ext
from agents.common import Policy
from config import EnvConfig, GraphConfig, make_any_config, parse_size
from env import GarbageTruckEnv, GraphTruckEnv, make_env
from train import RESULTS, run_name

EVAL_SEED0 = 10_000  # evaluation episodes use seeds that training never uses


def run_episode(policy: Policy, env: GarbageTruckEnv | GraphTruckEnv, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    done, info = False, {}
    while not done:
        obs, _, done, _, info = env.step(policy.act(env, obs, env.action_mask()))
    return info


def evaluate_policy(
    policy: Policy, cfg: EnvConfig | GraphConfig, episodes: int
) -> dict[str, float]:
    env = make_env(cfg)
    infos = [run_episode(policy, env, EVAL_SEED0 + i) for i in range(episodes)]
    return {
        "collected": float(np.mean([i["collected"] for i in infos])),
        "return_rate": float(np.mean([i["returned"] for i in infos])),
        "reward": float(np.mean([i["episode_reward"] for i in infos])),
    }


def convergence_step(log: Path) -> float:
    """First step where the 50-episode moving average reaches 90% of its final level."""
    df = pd.read_csv(log)
    if len(df) < 100:
        return float("nan")
    ma = df["reward"].rolling(50).mean()
    final = df["reward"].iloc[-max(50, len(df) // 10) :].mean()
    lo = df["reward"].iloc[:50].mean()
    thr = lo + 0.9 * (final - lo)
    hit = df.index[(ma >= thr) & (df.index >= 49)]
    return float(df["step"].iloc[hit[0]]) if len(hit) else float("nan")


def train_time(log: Path) -> float:
    df = pd.read_csv(log)
    return float(df["time"].iloc[-1]) if len(df) else float("nan")


def collect_rows(
    cfg: EnvConfig | GraphConfig,
    size: int | str,
    train_size: int | str,
    train_budget: float,
    seeds: list[int],
    episodes: int,
    results: Path,
    algos: list[str],
    train_safe: bool,
    tag: str = "",
) -> list[dict]:
    rows: list[dict] = []
    for algo in algos:
        if algo in BASELINES:
            m = evaluate_policy(load_policy(algo, Path(), 0), cfg, episodes)
            rows.append({"algo": algo, "seed": 0, **m})
            continue
        for s in seeds:
            name = run_name(algo, train_size, train_budget, train_safe, s) + tag
            path = results / "models" / f"{name}{model_ext(algo)}"
            if not path.exists():
                continue
            m = evaluate_policy(load_policy(algo, path, s), cfg, episodes)
            log = results / "logs" / f"{name}.csv"
            rows.append(
                {
                    "algo": algo,
                    "seed": s,
                    **m,
                    "train_time_s": train_time(log),
                    "conv_steps": convergence_step(log),
                }
            )
    return rows


def summarize(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    cols = [
        c for c in ("collected", "return_rate", "reward", "train_time_s", "conv_steps") if c in df
    ]
    g = df.groupby("algo", sort=False)[cols]
    means: pd.DataFrame = g.mean()  # pyright: ignore[reportAssignmentType]
    stds: pd.DataFrame = g.std(ddof=0)  # pyright: ignore[reportAssignmentType]
    out = means.add_suffix("_mean").join(stds.add_suffix("_std"))
    out["n_seeds"] = df.groupby("algo", sort=False).size()
    return out


def render_graph_episode(policy: Policy, cfg: GraphConfig, seed: int, out: Path) -> None:
    import matplotlib.pyplot as plt

    env = GraphTruckEnv(cfg)
    obs, _ = env.reset(seed=seed)
    g0 = set(env._garbage)
    path = [env.pos]
    picked: list[int] = []
    done, info = False, {}
    while not done:
        before = set(env._garbage)
        obs, _, done, _, info = env.step(policy.act(env, obs, env.action_mask()))
        if env.pos in before:
            picked.append(env.pos)
        path.append(env.pos)
    xy = env.g.xy
    fig, ax = plt.subplots(figsize=(8, 8))
    for u, nb in enumerate(env.g.nbrs):
        for v, _ in nb:
            if u < v:
                ax.plot(xy[[u, v], 0], xy[[u, v], 1], "-", color="#c8c8c8", lw=0.7)
    ax.plot(xy[path, 0], xy[path, 1], "-", color="tab:blue", lw=2, alpha=0.85)
    left = sorted(env._garbage)
    ax.scatter(*xy[sorted(g0)].T, c="lightgray", s=25, zorder=3, label="start")
    if picked:
        ax.scatter(*xy[picked].T, c="tab:green", s=45, zorder=4, label="collected")
    if left:
        ax.scatter(*xy[left].T, c="tab:red", marker="x", s=30, zorder=4, label="left")
    ax.scatter(*xy[env.start], c="k", marker="s", s=90, zorder=5, label="base")
    ax.set_aspect("equal")
    ax.set_title(
        f"Warszawa (OSM): collected={info['collected']} returned={info['returned']} "
        f"used {cfg.budget - env.budget_left:.0f} of {cfg.budget:.0f} m"
    )
    ax.legend(loc="upper right", fontsize=7)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def render_episode(policy: Policy, cfg: EnvConfig | GraphConfig, seed: int, out: Path) -> None:
    if isinstance(cfg, GraphConfig):
        return render_graph_episode(policy, cfg, seed, out)
    import matplotlib.pyplot as plt

    env = GarbageTruckEnv(cfg)
    obs, _ = env.reset(seed=seed)
    path = [env.pos]
    done, info = False, {}
    start_garbage = env.garbage_array()
    picked: list[tuple[int, int]] = []
    while not done:
        before = set(env._garbage)
        obs, _, done, _, info = env.step(policy.act(env, obs, env.action_mask()))
        if env.pos in before:
            picked.append(env.pos)
        path.append(env.pos)
    left = env.garbage_array()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(*zip(*path, strict=True), "-", color="tab:blue", lw=1, alpha=0.8)
    ax.scatter(start_garbage[:, 0], start_garbage[:, 1], c="lightgray", s=20, label="start")
    if picked:
        ax.scatter(*zip(*picked, strict=True), c="tab:green", s=30, label="collected")
    if len(left):
        ax.scatter(left[:, 0], left[:, 1], c="tab:red", marker="x", s=25, label="left")
    ax.scatter(*env.start, c="k", marker="s", s=60, label="start/end")
    ax.set_xlim(-1, env.n)
    ax.set_ylim(env.m, -1)
    ax.set_title(f"collected={info['collected']} returned={info['returned']}")
    ax.legend(loc="upper right", fontsize=7)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=parse_size, default=20, help="evaluation board size")
    p.add_argument("--budget", type=float, default=None, help="evaluation budget")
    p.add_argument("--train-size", type=int, default=None, help="board that models trained on")
    p.add_argument("--train-budget", type=float, default=None)
    p.add_argument("--tag", default="", help="model name suffix, e.g. _cur20")
    p.add_argument("--train-safe", action="store_true", help="models trained with safe_return")
    p.add_argument("--safe-return", action="store_true", help="safe_return during evaluation")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--algos", nargs="*", default=[*BASELINES, *LEARNED])
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out", type=Path, default=None, help="JSON/CSV output stem")
    p.add_argument("--render", default=None)
    p.add_argument("--render-seed", type=int, default=0)
    a = p.parse_args()

    cfg = make_any_config(a.size, a.budget, True if a.safe_return else None)
    tsize = a.train_size or a.size
    tcfg = make_any_config(tsize, a.train_budget)
    a.train_safe = a.train_safe or tcfg.safe_return
    rows = collect_rows(
        cfg,
        a.size,
        tsize,
        tcfg.budget,
        list(range(a.seeds)),
        a.episodes,
        a.results,
        a.algos,
        a.train_safe,
        a.tag,
    )
    table = summarize(rows)
    pd.set_option("display.width", 200)
    print(
        f"eval: size={a.size} budget={cfg.budget:g} safe_return={cfg.safe_return} "
        f"episodes={a.episodes} (models trained on {tsize}x{tsize}, budget {tcfg.budget:g})"
    )
    print(table.round(3).to_string())
    stem = a.out or a.results / "tables" / (
        f"eval_s{a.size}_b{cfg.budget:g}_from{tsize}{'_trsafe' if a.train_safe else ''}"
        f"{'_safe' if cfg.safe_return else ''}{a.tag}"
    )
    stem.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(stem.with_suffix(".csv"))
    pd.DataFrame(rows).to_csv(stem.with_name(stem.name + "_raw.csv"), index=False)
    stem.with_suffix(".json").write_text(json.dumps(table.round(4).to_dict("index"), indent=1))
    if a.render:
        algo = a.render
        if algo in BASELINES:
            pol = load_policy(algo, Path())
        else:
            name = run_name(algo, tsize, tcfg.budget, a.train_safe, 0) + a.tag
            pol = load_policy(algo, a.results / "models" / f"{name}{model_ext(algo)}")
        render_episode(pol, cfg, a.render_seed, a.results / "plots" / f"episode_{algo}.png")


if __name__ == "__main__":
    main()
