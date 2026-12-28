"""Run the full experiment grid in parallel (CPU only). Skips runs that already exist.

python run_experiments.py --stage base      # s5, s10, s20 for all algorithms, 5 seeds
python run_experiments.py --stage safe      # PPO and DQN with safe_return on s20
python run_experiments.py --stage curriculum  # s10 -> s20 -> s100 fine-tuning
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agents import LEARNED, model_ext
from config import make_any_config, make_config
from train import RESULTS, run_name

NEURAL = [a for a in LEARNED if a not in ("qlearning", "sarsa")]
MAIN_PAIR = ("dqn", "ppo")
SEEDS = range(5)


def job(
    algo: str,
    size: int | str,
    seed: int,
    steps: int | None = None,
    safe: bool = False,
    init: Path | None = None,
    tag: str = "",
) -> tuple[list[str], Path]:
    cfg = make_any_config(size, None, safe or None)
    name = run_name(algo, size, cfg.budget, safe, seed) + tag
    out = RESULTS / "models" / f"{name}{model_ext(algo)}"
    cmd = [
        sys.executable,
        "train.py",
        "--algo",
        algo,
        "--size",
        str(size),
        "--seed",
        str(seed),
        "--tag",
        tag,
    ]
    if steps:
        cmd += ["--steps", str(steps)]
    if safe:
        cmd.append("--safe-return")
    if init:
        cmd += ["--init", str(init)]
    return cmd, out


def run(jobs: list[tuple[list[str], Path]], workers: int) -> None:
    todo = [j for j in jobs if not j[1].exists()]
    print(f"{len(todo)} of {len(jobs)} runs to do", flush=True)

    def go(j: tuple[list[str], Path]) -> None:
        r = subprocess.run(j[0], check=False, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(
                f"run failed ({r.returncode}): {' '.join(j[0])}\n{r.stderr.strip()}"
            )
        print(r.stdout.strip(), flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(go, todo))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        choices=["base", "safe", "curriculum", "hard", "renewable", "warsaw"],
        required=True,
    )
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    jobs: list[tuple[list[str], Path]] = []
    if a.stage == "base":
        for size, steps in ((5, 150_000), (10, None), (20, None)):
            algos = LEARNED if size == 5 else NEURAL
            for algo in algos:
                st = 300_000 if algo in ("qlearning", "sarsa") else steps
                jobs += [job(algo, size, s, st) for s in SEEDS]
    elif a.stage == "hard":  # 30x30, corner start, clustered garbage, safe_return
        steps = {
            "dqn": 600_000,
            "ppo": 1_000_000,
            "a2c": 1_000_000,
            "reinforce_baseline": 1_000_000,
        }
        for algo, st in steps.items():
            jobs += [job(algo, 30, s, st, safe=True) for s in SEEDS]
    elif a.stage == "renewable":  # fixed, renewable sources (scenario s30r)
        for algo, st in {"dqn": 800_000, "ppo": 1_500_000}.items():
            jobs += [job(algo, "30r", s, st, safe=True) for s in SEEDS]
    elif a.stage == "warsaw":  # road graph from OpenStreetMap, safe_return
        steps = {"dqn": 400_000, "ppo": 800_000, "a2c": 800_000, "reinforce_baseline": 800_000}
        for algo, st in steps.items():
            jobs += [job(algo, "warsaw", s, st, safe=True) for s in SEEDS]
    elif a.stage == "safe":  # main comparison: DQN and PPO trained and tested with safe_return
        jobs = [job(al, 20, s, safe=True) for al in MAIN_PAIR for s in SEEDS]
    else:
        for algo in MAIN_PAIR:
            for s in SEEDS:
                src10 = (
                    RESULTS
                    / "models"
                    / (run_name(algo, 10, make_config(size=10).budget, False, s) + model_ext(algo))
                )
                j20 = job(algo, 20, s, 300_000, init=src10, tag="_cur20")
                jobs.append(j20)
        run(jobs, a.workers)
        jobs = []
        for algo in MAIN_PAIR:
            for s in SEEDS:
                src20 = (
                    RESULTS
                    / "models"
                    / (
                        run_name(algo, 20, make_config(size=20).budget, False, s)
                        + "_cur20"
                        + model_ext(algo)
                    )
                )
                jobs.append(job(algo, 100, s, 300_000, init=src20, tag="_cur100"))
    run(jobs, a.workers)


if __name__ == "__main__":
    main()
