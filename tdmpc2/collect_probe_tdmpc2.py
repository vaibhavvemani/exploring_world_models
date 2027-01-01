"""Record the 10 TD-MPC2 episodes of the shared probe dataset, with full planning (see probe_dataset.py)."""

import argparse
from pathlib import Path

import bench
import numpy as np
import probe_dataset
import torch


def main(args):
    _, agent = bench.load_final(args, seed=probe_dataset.ENV_SEED)

    def start_episode(slot):
        def act(frames, rewards):
            stacked = bench.stack_frames(np.stack(([frames[0]] * 2 + frames)[-3:]))[-1]
            return bench.act(agent, torch.from_numpy(stacked), t0=len(frames) == 1, eval_mode=True).numpy()
        return act

    probe_dataset.fill_slots(args.data, "tdmpc2", start_episode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path, required=True, help="Finished run; the dataset uses seed 7")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=bench.DEFAULT_UPSTREAM)
    main(parser.parse_args())
