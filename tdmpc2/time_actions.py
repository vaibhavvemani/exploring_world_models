"""Decision time: seconds from a stacked image on the CPU to an action on the CPU, one at a time."""

import argparse
import os
from pathlib import Path
import subprocess
import time

import bench
import numpy as np
import torch


def other_runs():
    """Our other scripts that are running: they would share the GPU and spoil the timing."""
    found = subprocess.run(["pgrep", "-af", r"python.*(train_tdmpc2|eval_tdmpc2|export_latents|time_actions)\.py"],
                           capture_output=True, text=True).stdout.splitlines()
    return [line for line in found if int(line.split()[0]) not in (os.getpid(), os.getppid())]


def main(args):
    if other_runs():
        raise SystemExit("Other runs are active; timing needs the GPU alone:\n" + "\n".join(other_runs()))
    env, agent = bench.load_final(args, seed=2000)
    obs, t0, seconds = env.reset(), True, []
    for _ in range(args.warmup + args.actions):  # Warm-up covers torch.compile.
        torch.cuda.synchronize()
        start = time.perf_counter()
        action = bench.act(agent, obs, t0=t0, eval_mode=True)  # Returns on the CPU, so it is finished.
        seconds.append(time.perf_counter() - start)
        obs, _, done, _ = env.step(action)
        t0 = done
        if done:
            obs = env.reset()
    seconds = np.array(seconds[args.warmup:])
    bench.write_json(args.logdir / "decision_time.json", {
        "actions": len(seconds), "gpu": torch.cuda.get_device_name(0),
        "decision_seconds/mean": float(seconds.mean()), "decision_seconds/median": float(np.median(seconds)),
        "decision_seconds/p95": float(np.percentile(seconds, 95)), "decision_seconds/max": float(seconds.max())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=bench.DEFAULT_UPSTREAM)
    parser.add_argument("--actions", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=600, help="Untimed actions; spans one reset.")
    main(parser.parse_args())
