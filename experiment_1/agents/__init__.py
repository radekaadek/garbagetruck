"""Registry of algorithms: training functions and model loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agents.baselines import make_baseline
from agents.common import EpisodeLog, Policy

__all__ = ["EpisodeLog", "Policy"]
from agents.dqn import DQNPolicy, train_dqn
from agents.pg import PGPolicy, train_a2c, train_reinforce
from agents.ppo import PPOPolicy, train_ppo
from agents.tabular import TabularPolicy, train_tabular
from config import EnvConfig, GraphConfig

BASELINES = ("random", "greedy", "orienteering", "orienteering_wide")
TABULAR = ("qlearning", "sarsa")
LEARNED = (
    "qlearning",
    "sarsa",
    "dqn",
    "ddqn",
    "dueling",
    "reinforce",
    "reinforce_baseline",
    "a2c",
    "ppo",
)
MODEL_SUFFIX = {"qlearning": ".pkl", "sarsa": ".pkl", "ppo": ".zip"}


def model_ext(algo: str) -> str:
    return MODEL_SUFFIX.get(algo, ".pt")


def _loader(algo: str) -> Any:
    if algo in TABULAR:
        return TabularPolicy
    if algo in ("dqn", "ddqn", "dueling"):
        return DQNPolicy
    if algo in ("reinforce", "reinforce_baseline", "a2c"):
        return PGPolicy
    if algo == "ppo":
        return PPOPolicy
    raise KeyError(algo)


def load_policy(algo: str, path: Path, seed: int = 0) -> Policy:
    if algo in BASELINES:
        return make_baseline(algo, seed)
    return _loader(algo).load(path)


def train_policy(
    algo: str,
    cfg: EnvConfig | GraphConfig,
    steps: int,
    seed: int,
    log: EpisodeLog,
    init: Path | None = None,
    snapshot: Any = None,
    snapshot_steps: Any = (),
) -> Any:
    snap = {"snapshot": snapshot, "snapshot_steps": snapshot_steps}
    if snapshot is not None and algo not in ("dqn", "ddqn", "dueling", "ppo"):
        raise ValueError("snapshots are supported for DQN variants and PPO only")
    if algo in TABULAR:
        if init is not None:
            raise ValueError(f"--init is not supported for {algo}")
        if not isinstance(cfg, EnvConfig):
            raise ValueError("tabular methods work on the grid environment only")
        return train_tabular(cfg, steps, seed, log, sarsa=algo == "sarsa")
    ini = _loader(algo).load(init) if init is not None else None
    if algo == "dqn":
        return train_dqn(cfg, steps, seed, log, init=ini, **snap)
    if algo == "ddqn":
        return train_dqn(cfg, steps, seed, log, double=True, init=ini, **snap)
    if algo == "dueling":
        return train_dqn(cfg, steps, seed, log, double=True, dueling=True, init=ini, **snap)
    if algo == "reinforce":
        return train_reinforce(cfg, steps, seed, log, baseline=False, init=ini)
    if algo == "reinforce_baseline":
        return train_reinforce(cfg, steps, seed, log, baseline=True, init=ini)
    if algo == "a2c":
        return train_a2c(cfg, steps, seed, log, init=ini)
    if algo == "ppo":
        return train_ppo(cfg, steps, seed, log, init=ini, **snap)
    raise KeyError(algo)
