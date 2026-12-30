"""Pygame replay of one model at several training checkpoints, side by side.

Every panel plays the same episode (same seed) with the checkpoint from a different
training step. Train with snapshots first, for example:

    python train.py --algo dqn --size 10 --budget 40 --tag _viz \
        --snapshots 3000 20000 50000 90000 150000 400000
    python visualize.py --algo dqn --size 10 --budget 40 --tag _viz

Keys: SPACE pause, UP/DOWN speed, N next episode seed, R restart, ESC quit.
"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agents import load_policy, model_ext
from agents.common import Policy
from config import make_config, parse_size
from env import GarbageTruckEnv
from train import RESULTS, run_name

BG = (24, 26, 31)
GRID = (44, 47, 54)
GARBAGE = (214, 69, 65)
TRUCK = (66, 165, 245)
BASE = (240, 240, 240)
TRAIL = (38, 70, 105)
OK = (102, 187, 106)
FAIL = (239, 154, 46)
TEXT = (225, 225, 225)


@dataclass
class Panel:
    label: str
    policy: Policy
    env: GarbageTruckEnv
    obs: np.ndarray
    trail: list[tuple[int, int]]
    info: dict


def find_checkpoints(algo: str, name: str, results: Path) -> list[tuple[int, Path]]:
    d = results / "checkpoints" / name
    out = []
    for f in sorted(d.glob(f"step_*{model_ext(algo)}")):
        m = re.search(r"step_(\d+)", f.name)
        if m:
            out.append((int(m.group(1)), f))
    return out


def fmt_steps(n: int) -> str:
    return f"{n / 1000:.0f}k" if n >= 1000 else str(n)


def new_panels(cks: list[tuple[str, Policy]], cfg, seed: int) -> list[Panel]:
    panels = []
    for label, pol in cks:
        env = GarbageTruckEnv(cfg)
        obs, _ = env.reset(seed=seed)
        panels.append(Panel(label, pol, env, obs, [env.pos], {}))
    return panels


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="dqn")
    p.add_argument("--size", type=parse_size, default=10)
    p.add_argument("--budget", type=int, default=None)
    p.add_argument("--seed", type=int, default=0, help="training seed of the model")
    p.add_argument("--episode-seed", type=int, default=10_000)
    p.add_argument("--safe-return", action="store_true")
    p.add_argument("--tag", default="_viz")
    p.add_argument("--cols", type=int, default=3)
    p.add_argument("--panel", type=int, default=340, help="panel size in pixels")
    p.add_argument("--fps", type=int, default=8, help="steps per second")
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--screenshot", type=Path, default=None, help="save a PNG after N steps, quit")
    p.add_argument("--screenshot-steps", type=int, default=25)
    a = p.parse_args()

    if a.screenshot is not None:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    cfg = make_config(size=a.size, budget=a.budget, safe_return=True if a.safe_return else None)
    name = run_name(a.algo, a.size, cfg.budget, cfg.safe_return, a.seed) + a.tag
    found = find_checkpoints(a.algo, name, a.results)
    if not found:
        raise SystemExit(f"no checkpoints in {a.results / 'checkpoints' / name}")
    cks = [(f"{a.algo} @ {fmt_steps(step)} steps", load_policy(a.algo, f)) for step, f in found]
    # the safe_return flag changes the mask only, so it can be used for any checkpoint

    n = len(cks)
    cols = min(a.cols, n)
    rows = (n + cols - 1) // cols
    head, pad = 54, 10
    pw = a.panel
    pygame.init()
    screen = pygame.display.set_mode((cols * (pw + pad) + pad, rows * (pw + head + pad) + pad))
    pygame.display.set_caption(f"Garbage Truck: {a.algo} during training")
    font = pygame.font.SysFont("monospace", 15)
    big = pygame.font.SysFont("monospace", 17, bold=True)
    clock = pygame.time.Clock()
    cell = pw / max(cfg.size)

    seed = a.episode_seed
    panels = new_panels(cks, cfg, seed)
    paused, fps, done_wait, steps_done = False, a.fps, 0, 0

    def draw() -> None:
        screen.fill(BG)
        for i, pn in enumerate(panels):
            ox = pad + (i % cols) * (pw + pad)
            oy = pad + (i // cols) * (pw + head + pad)
            env = pn.env
            screen.blit(big.render(pn.label, True, TEXT), (ox, oy))
            if pn.env.done:
                ok = bool(pn.info.get("returned"))
                status, col = ("returned" if ok else "NOT returned"), (OK if ok else FAIL)
            else:
                status, col = "driving", TEXT
            line = f"garbage {env.collected:2d}  budget {env.budget_left:3d}  {status}"
            screen.blit(font.render(line, True, col), (ox, oy + 24))
            top = oy + head
            pygame.draw.rect(screen, GRID, (ox, top, env.n * cell, env.m * cell), 1)
            for x, y in pn.trail:
                pygame.draw.rect(
                    screen, TRAIL, (ox + x * cell + 1, top + y * cell + 1, cell - 2, cell - 2)
                )
            for x, y in env._garbage:
                c = (ox + (x + 0.5) * cell, top + (y + 0.5) * cell)
                pygame.draw.circle(screen, GARBAGE, c, max(2, cell * 0.3))
            ex, ey = env.end
            pygame.draw.rect(
                screen, BASE, (ox + ex * cell + 1, top + ey * cell + 1, cell - 2, cell - 2), 2
            )
            tx, ty = env.pos
            pygame.draw.rect(
                screen, TRUCK, (ox + tx * cell + 2, top + ty * cell + 2, cell - 4, cell - 4)
            )
        pygame.display.flip()

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_UP:
                    fps = min(120, fps * 2)
                elif ev.key == pygame.K_DOWN:
                    fps = max(1, fps // 2)
                elif ev.key in (pygame.K_n, pygame.K_r):
                    seed += ev.key == pygame.K_n
                    panels = new_panels(cks, cfg, seed)
                    done_wait = 0
        if not paused:
            alive = [pn for pn in panels if not pn.env.done]
            for pn in alive:
                pn.obs, _, _, _, pn.info = pn.env.step(
                    pn.policy.act(pn.env, pn.obs, pn.env.action_mask())
                )
                pn.trail.append(pn.env.pos)
            steps_done += 1
            if not alive:
                done_wait += 1
                if done_wait > fps * 2:  # show the result for about 2 s, then the next seed
                    seed += 1
                    panels = new_panels(cks, cfg, seed)
                    done_wait = 0
        draw()
        if a.screenshot is not None and steps_done >= a.screenshot_steps:
            pygame.image.save(screen, str(a.screenshot))
            break
        clock.tick(fps)
    pygame.quit()


if __name__ == "__main__":
    main()
