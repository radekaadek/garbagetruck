"""Train one agent: python train.py --algo ppo --size 20 --budget 80 --seed 0"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from agents import LEARNED, EpisodeLog, model_ext, train_policy
from config import TrainDefaults, make_any_config, parse_size

RESULTS = Path(__file__).parent / "results"


def run_name(algo: str, size: int | str, budget: float, safe: bool, seed: int) -> str:
    return f"{algo}_s{size}_b{budget:g}{'_safe' if safe else ''}_seed{seed}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=LEARNED, required=True)
    p.add_argument("--size", type=parse_size, default=20, help="side of a square board")
    p.add_argument("--budget", type=float, default=None, help="steps (grid) or metres (graph)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None, help="environment steps")
    p.add_argument("--safe-return", action="store_true")
    p.add_argument("--init", type=Path, default=None, help="model to start from (curriculum)")
    p.add_argument("--tag", default="", help="suffix of the run name")
    p.add_argument(
        "--snapshots",
        type=int,
        nargs="*",
        default=[],
        help="steps at which to save checkpoints (dqn variants, ppo)",
    )
    p.add_argument("--results", type=Path, default=RESULTS)
    a = p.parse_args()

    size = a.size
    cfg = make_any_config(size, a.budget, True if a.safe_return else None)
    steps = a.steps if a.steps is not None else TrainDefaults().steps[a.algo]
    name = run_name(a.algo, size, cfg.budget, cfg.safe_return, a.seed) + a.tag
    log = EpisodeLog(a.results / "logs" / f"{name}.csv")
    t0 = time.time()
    ckpt_dir = a.results / "checkpoints" / name

    def snapshot(step: int, pol: Any) -> None:
        pol.save(ckpt_dir / f"step_{step:08d}{model_ext(a.algo)}")

    policy = train_policy(
        a.algo,
        cfg,
        steps,
        a.seed,
        log,
        a.init,
        snapshot=snapshot if a.snapshots else None,
        snapshot_steps=a.snapshots,
    )
    log.close()
    secs = time.time() - t0
    path = a.results / "models" / f"{name}{model_ext(a.algo)}"
    policy.save(path)
    print(f"{name}: {steps} steps in {secs:.0f}s -> {path}")


if __name__ == "__main__":
    main()
