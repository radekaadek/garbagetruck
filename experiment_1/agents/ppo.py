"""PPO with action masking (MaskablePPO from sb3-contrib)."""

from __future__ import annotations

from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from agents.common import EpisodeLog, seed_everything
from config import EnvConfig, GraphConfig
from env import make_env


class PPOPolicy:
    def __init__(self, model: MaskablePPO):
        self.model = model

    def act(self, env: Any, obs: np.ndarray, mask: np.ndarray) -> int:
        a, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
        return int(a)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path.with_suffix("")))

    @classmethod
    def load(cls, path: Path) -> PPOPolicy:
        return cls(MaskablePPO.load(str(path.with_suffix("")), device="cpu"))


class _LogCallback(BaseCallback):
    def __init__(
        self,
        log: EpisodeLog,
        snapshot: Callable[[int, PPOPolicy], None] | None = None,
        snapshot_steps: Collection[int] = (),
    ):
        super().__init__()
        self.ep_log = log
        self.snapshot = snapshot
        self.pending = sorted(snapshot_steps)

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"], strict=True):
            if done:
                self.ep_log.log(self.num_timesteps, info)
        while self.snapshot is not None and self.pending and self.num_timesteps >= self.pending[0]:
            assert isinstance(self.model, MaskablePPO)
            self.snapshot(self.pending.pop(0), PPOPolicy(self.model))
        return True


def train_ppo(
    cfg: EnvConfig | GraphConfig,
    steps: int,
    seed: int,
    log: EpisodeLog,
    init: PPOPolicy | None = None,
    n_envs: int = 8,
    snapshot: Callable[[int, PPOPolicy], None] | None = None,
    snapshot_steps: Collection[int] = (),
) -> PPOPolicy:
    seed_everything(seed)
    venv = DummyVecEnv([lambda: make_env(cfg) for _ in range(n_envs)])
    venv.seed(seed)
    if init is not None:
        model = init.model
        model.set_env(venv)
    else:
        model = MaskablePPO(
            "MlpPolicy",
            venv,
            n_steps=256,
            batch_size=256,
            n_epochs=4,
            learning_rate=3e-4,
            gamma=0.99,
            ent_coef=0.01,
            policy_kwargs={"net_arch": [128, 128]},
            seed=seed,
            device="cpu",
            verbose=0,
        )
    model.learn(
        total_timesteps=steps,
        callback=_LogCallback(log, snapshot, snapshot_steps),
        reset_num_timesteps=True,
    )
    return PPOPolicy(model)
