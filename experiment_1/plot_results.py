"""Learning curves (mean +- std over seeds) and a summary table.

python plot_results.py --size 20 --budget 80
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agents import LEARNED
from config import make_config, parse_size
from train import RESULTS, run_name


def curve(log: Path, grid: np.ndarray, window: int = 100, col: str = "reward") -> np.ndarray:
    df = pd.read_csv(log)
    y = np.asarray(df[col].rolling(window, min_periods=10).mean())
    return np.interp(grid, df["step"].to_numpy(), y, left=np.nan)


def plot_curves(size: int | str, budget: int, safe: bool, tag: str, results: Path) -> Path | None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    any_curve = False
    for algo in LEARNED:
        logs = sorted(
            (results / "logs").glob(
                f"{run_name(algo, size, budget, safe, 0).replace('seed0', 'seed*')}{tag}.csv"
            )
        )
        if not logs:
            continue
        max_step = min(pd.read_csv(f)["step"].iloc[-1] for f in logs)
        grid = np.linspace(0, max_step, 200)
        for ax, col in zip(axes, ("reward", "collected"), strict=True):
            ys = np.stack([curve(f, grid, col=col) for f in logs])
            m, s = np.nanmean(ys, 0), np.nanstd(ys, 0)
            ax.plot(grid, m, label=f"{algo} (n={len(logs)})")
            ax.fill_between(grid, m - s, m + s, alpha=0.15)
        any_curve = True
    if not any_curve:
        plt.close(fig)
        return None
    for ax, title in zip(axes, ("episode reward", "collected garbage"), strict=True):
        ax.set_xlabel("training steps")
        ax.set_title(f"{title} (train, 100-episode mean), {size}x{size}, B={budget}")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    out = results / "plots" / f"curves_s{size}_b{budget}{'_safe' if safe else ''}{tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def markdown_table(csv: Path) -> str:
    df = pd.read_csv(csv, index_col=0)

    def pm(c: str, d: int = 2):
        return (
            df[f"{c}_mean"].map(lambda v: f"{v:.{d}f}")
            + " ± "
            + df[f"{c}_std"].map(lambda v: f"{v:.{d}f}")
        )

    t = pd.DataFrame(
        {
            "collected": pm("collected"),
            "return rate": pm("return_rate"),
            "reward": pm("reward"),
        }
    )
    if "train_time_s_mean" in df:
        t["train time [s]"] = pm("train_time_s", 0)
        t["steps to converge"] = pm("conv_steps", 0)
    t["seeds"] = df["n_seeds"]
    t = t.replace(r"nan ± nan", "-", regex=True)
    return t.to_markdown()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=parse_size, default=20)
    p.add_argument("--budget", type=int, default=None)
    p.add_argument("--safe", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--table", type=Path, default=None, help="evaluate.py CSV to print as markdown")
    a = p.parse_args()
    budget = a.budget or make_config(size=a.size).budget
    out = plot_curves(a.size, budget, a.safe, a.tag, a.results)
    print("curves:", out)
    if a.table:
        print(markdown_table(a.table))


if __name__ == "__main__":
    main()
