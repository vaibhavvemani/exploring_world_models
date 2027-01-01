"""Record the 10 Dreamer episodes of the shared probe dataset (see probe_dataset.py).

Run it in the Dreamer environment. It needs probe_dataset.py next to it and the logdir of a finished run of
DreamerV3_DMC_Walker.ipynb (config.yaml and ckpt/). In Colab:

  !MUJOCO_GL=egl /content/.venv-v3/bin/python collect_probe_dreamer.py \\
      --upstream /content/dreamerv3 --logdir LOGDIR --data walker_probe
"""

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import elements
import numpy as np
import probe_dataset
from ruamel.yaml import YAML


def main(args):
    sys.path.insert(0, str(args.upstream.resolve()))
    from dreamerv3 import main as upstream

    # Restore the agent the same way as the notebook's evaluation cell.
    logdir = args.logdir.resolve()
    config = elements.Config(YAML(typ="safe").load((logdir / "config.yaml").read_text()))
    config = config.update(logdir=str(logdir))  # The run may have been moved since training.
    agent = upstream.make_agent(config)
    checkpoint = elements.Checkpoint(logdir / "ckpt")
    checkpoint.agent = agent
    checkpoint.load(keys=["agent"])

    def start_episode(slot):
        carry = agent.init_policy(1)

        def act(frames, rewards):
            nonlocal carry
            first = len(frames) == 1
            obs = dict(image=frames[-1], reward=np.float32(0 if first else rewards[-1]),
                       is_first=np.bool_(first), is_last=np.bool_(False), is_terminal=np.bool_(False))
            carry, action, _ = agent.policy(carry, {k: np.asarray(v)[None] for k, v in obs.items()}, mode="eval")
            return action["action"][0]
        return act

    probe_dataset.fill_slots(args.data, "dreamer", start_episode)
    probe_dataset.check(args.data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream", type=Path, required=True, help="Pinned DreamerV3 checkout")
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Unzipped shared dataset")
    main(parser.parse_args())
