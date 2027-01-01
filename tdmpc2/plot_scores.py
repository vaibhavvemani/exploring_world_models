"""One learning-curve figure from any runs that have a scores.jsonl (Dreamer or TD-MPC2).

    python tdmpc2/plot_scores.py --out curves.png --run TD-MPC2=runs/a_seed7 --run DreamerV3=runs/b_seed7

Repeat a name to group seeds: thin lines are seeds, the thick line is their mean.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#D55E00", "#0072B2", "#009E73", "#CC79A7"]


def load_scores(logdir):
    rows = [json.loads(line) for line in (Path(logdir) / "scores.jsonl").read_text().splitlines() if line.strip()]
    return np.array([r["step"] for r in rows], float), np.array([r["episode/score"] for r in rows], float)


def smooth(steps, scores, window=10):
    """The Dreamer notebook's 10-episode moving average."""
    window = min(window, len(scores))
    return steps[window - 1:], np.convolve(scores, np.ones(window) / window, mode="valid")


def main(args):
    groups = {}
    for run in args.run:
        name, path = run.split("=", 1)
        groups.setdefault(name, []).append(smooth(*load_scores(path)))
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for (name, curves), color in zip(groups.items(), COLORS):
        for steps, scores in curves:
            ax.plot(steps / 1000, scores, color=color, alpha=0.35, linewidth=1)
        grid = np.linspace(max(s[0] for s, _ in curves), min(s[-1] for s, _ in curves), 200)
        mean = np.mean([np.interp(grid, s, y) for s, y in curves], axis=0)
        ax.plot(grid / 1000, mean, color=color, linewidth=2.4, label=f"{name} ({len(curves)} seeds)")
        print(f"{name}: {len(curves)} runs, final 10-episode mean {np.mean([y[-1] for _, y in curves]):.1f}")
    ax.set(title="walker_walk from pixels (training episodes)", xlabel="Environment steps (thousands)",
           ylabel="Episode return (max 1000)", ylim=(0, 1020))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend()
    fig.savefig(args.out, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", required=True, metavar="NAME=LOGDIR")
    parser.add_argument("--out", type=Path, default=Path("scores.png"))
    main(parser.parse_args())
