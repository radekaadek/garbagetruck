"""Policy gradient methods written from scratch: REINFORCE (with/without baseline) and A2C."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from agents.common import EpisodeLog, mask_from_obs, masked_logits, mlp, seed_everything
from config import EnvConfig, GraphConfig
from env import MASK_SLICE, make_env


class ActorCritic(nn.Module):
    def __init__(
        self, obs_dim: int, hidden: int = 128, n_actions: int = 4, mask_slice: slice = MASK_SLICE
    ):
        super().__init__()
        self.mask_slice = mask_slice
        self.n_actions = n_actions
        self.actor = mlp(obs_dim, n_actions, hidden)
        self.critic = mlp(obs_dim, 1, hidden)

    def dist(self, obs: torch.Tensor) -> torch.distributions.Categorical:
        mask = mask_from_obs(obs, self.mask_slice)
        return torch.distributions.Categorical(logits=masked_logits(self.actor(obs), mask))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


class PGPolicy:
    def __init__(self, ac: ActorCritic):
        self.ac = ac

    @torch.no_grad()
    def act(self, env: Any, obs: np.ndarray, mask: np.ndarray) -> int:
        logits = self.ac.actor(torch.as_tensor(obs).unsqueeze(0))[0].numpy()
        return int(np.argmax(np.where(mask, logits, -np.inf)))  # greedy at test time

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        first = next(self.ac.parameters())
        torch.save(
            {
                "state": self.ac.state_dict(),
                "obs_dim": int(first.shape[1]),
                "n_actions": int(self.ac.n_actions),
                "mask": (self.ac.mask_slice.start, self.ac.mask_slice.stop),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> PGPolicy:
        d = torch.load(path, weights_only=True)
        m = d.get("mask", (MASK_SLICE.start, MASK_SLICE.stop))
        ac = ActorCritic(d["obs_dim"], n_actions=d.get("n_actions", 4), mask_slice=slice(*m))
        ac.load_state_dict(d["state"])
        ac.eval()
        return cls(ac)


def train_reinforce(
    cfg: EnvConfig | GraphConfig,
    steps: int,
    seed: int,
    log: EpisodeLog,
    baseline: bool,
    init: PGPolicy | None = None,
    gamma: float = 0.99,
    lr: float = 1e-3,
    episodes_per_update: int = 16,
    ent_coef: float = 0.01,
) -> PGPolicy:
    seed_everything(seed)
    env = make_env(cfg)
    ac = ActorCritic(env.obs_dim, n_actions=env.n_actions, mask_slice=env.mask_slice)
    if init is not None:
        ac.load_state_dict(init.ac.state_dict())
    params = list(ac.actor.parameters()) + (list(ac.critic.parameters()) if baseline else [])
    opt = torch.optim.Adam(params, lr=lr)
    t = 0
    first = True
    while t < steps:
        obs_l: list[np.ndarray] = []
        act_l: list[int] = []
        ret_l: list[float] = []
        for _ in range(episodes_per_update):
            obs, _ = env.reset(seed=seed if first else None)
            first = False
            rews: list[float] = []
            done = False
            info: dict = {}
            while not done:
                with torch.no_grad():
                    a = int(ac.dist(torch.as_tensor(obs).unsqueeze(0)).sample().item())
                obs_l.append(obs)
                act_l.append(a)
                obs, r, done, _, info = env.step(a)
                rews.append(r)
                t += 1
            log.log(t, info)
            g, run = [], 0.0
            for r in reversed(rews):
                run = r + gamma * run
                g.append(run)
            ret_l += g[::-1]
        o = torch.as_tensor(np.array(obs_l))
        a_t = torch.as_tensor(act_l)
        g_t = torch.as_tensor(ret_l, dtype=torch.float32)
        dist = ac.dist(o)
        if baseline:
            v = ac.value(o)
            adv = (g_t - v).detach()
            loss_v = 0.5 * ((g_t - v) ** 2).mean()
        else:
            adv, loss_v = g_t, torch.zeros(())
        loss = -(dist.log_prob(a_t) * adv).mean() - ent_coef * dist.entropy().mean() + loss_v
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    ac.eval()
    return PGPolicy(ac)


def train_a2c(
    cfg: EnvConfig | GraphConfig,
    steps: int,
    seed: int,
    log: EpisodeLog,
    init: PGPolicy | None = None,
    n_envs: int = 8,
    n_steps: int = 16,
    gamma: float = 0.99,
    lr: float = 7e-4,
    ent_coef: float = 0.01,
    vf_coef: float = 0.5,
) -> PGPolicy:
    seed_everything(seed)
    envs = [make_env(cfg) for _ in range(n_envs)]
    ac = ActorCritic(envs[0].obs_dim, n_actions=envs[0].n_actions, mask_slice=envs[0].mask_slice)
    if init is not None:
        ac.load_state_dict(init.ac.state_dict())
    opt = torch.optim.Adam(ac.parameters(), lr=lr)
    obs = np.stack([e.reset(seed=seed * 1000 + i)[0] for i, e in enumerate(envs)])
    t = 0
    while t < steps:
        ob_b, ac_b, rw_b, dn_b = [], [], [], []
        for _ in range(n_steps):
            ot = torch.as_tensor(obs)
            with torch.no_grad():
                a = ac.dist(ot).sample().numpy()
            rew = np.zeros(n_envs, np.float32)
            dn = np.zeros(n_envs, np.float32)
            nxt = np.empty_like(obs)
            for i, e in enumerate(envs):
                o2, r, done, _, info = e.step(int(a[i]))
                rew[i], dn[i] = r, done
                if done:
                    log.log(t + i + 1, info)
                    o2, _ = e.reset()
                nxt[i] = o2
            ob_b.append(obs)
            ac_b.append(a)
            rw_b.append(rew)
            dn_b.append(dn)
            obs = nxt
            t += n_envs
        with torch.no_grad():
            last_v = ac.value(torch.as_tensor(obs)).numpy()
        ret = np.zeros((n_steps, n_envs), np.float32)
        run = last_v
        for k in reversed(range(n_steps)):
            run = rw_b[k] + gamma * (1.0 - dn_b[k]) * run
            ret[k] = run
        o = torch.as_tensor(np.concatenate(ob_b))
        a_t = torch.as_tensor(np.concatenate(ac_b))
        g_t = torch.as_tensor(ret.reshape(-1))
        dist = ac.dist(o)
        v = ac.value(o)
        adv = (g_t - v).detach()
        loss = (
            -(dist.log_prob(a_t) * adv).mean()
            + vf_coef * ((g_t - v) ** 2).mean()
            - ent_coef * dist.entropy().mean()
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
        opt.step()
    ac.eval()
    return PGPolicy(ac)
