"""Shared helpers: seeding, episode logging, masked action selection, policy interface."""

from __future__ import annotations

import csv
import random
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch import nn

from env import MASK_SLICE

EnvLike = Any  # GarbageTruckEnv or GraphTruckEnv (both expose the same attributes)


class Policy(Protocol):
    """Anything that can pick a legal action for the current state of an environment."""

    def act(self, env: EnvLike, obs: np.ndarray, mask: np.ndarray) -> int: ...


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def mask_from_obs(obs: torch.Tensor, sl: slice = MASK_SLICE) -> torch.Tensor:
    return obs[..., sl] > 0.5


def mlp(inp: int, out: int, hidden: int = 128, layers: int = 2) -> nn.Sequential:
    mods: list[nn.Module] = []
    d = inp
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    mods.append(nn.Linear(d, out))
    return nn.Sequential(*mods)


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask, -1e9)


class EpisodeLog:
    """CSV log with one row per finished training episode."""

    def __init__(self, path: Path | None):
        self.t0 = time.time()
        self.f = None
        self.w = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.f = open(path, "w", newline="")  # noqa: SIM115
            self.w = csv.writer(self.f)
            self.w.writerow(["step", "time", "reward", "collected", "returned", "ep_steps"])

    def log(self, step: int, info: dict[str, Any]) -> None:
        if self.w is None:
            return
        self.w.writerow(
            [
                step,
                f"{time.time() - self.t0:.2f}",
                f"{info['episode_reward']:.4f}",
                info["collected"],
                int(info["returned"]),
                info["episode_steps"],
            ]
        )

    def close(self) -> None:
        if self.f is not None:
            self.f.close()
