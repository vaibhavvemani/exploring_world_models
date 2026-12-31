"""Run the paper-linked DreamerV3 implementation on the V1 notebook's Pendulum.

From the project directory, set up a separate Python 3.11 environment:

    python3.11 -m venv .venv-v3
    source .venv-v3/bin/activate
    python -m pip install -r requirements-dreamerv3.txt
    git clone https://github.com/danijar/dreamerv3.git /tmp/dreamerv3
    git -C /tmp/dreamerv3 checkout e01491fad6434b2245a3b8ca201dd7faedcc458c
    python train_dreamerv3.py --upstream /tmp/dreamerv3 --logdir /tmp/v3-smoke --smoke

For the partial-observation experiment, use --hide-velocity here and set
observe_velocity = False in the V1 notebook. Use a fresh logdir for each run.
"""

import argparse
from pathlib import Path
import sys

import elements
import gymnasium as gym
import numpy as np


ACTION_REPEAT = 2
VELOCITY_LIMIT = 8.0
OBSERVATION_SCALE = np.array([1.0, 1.0, VELOCITY_LIMIT], dtype=np.float32)


class Pendulum:
    """Translate Gymnasium transitions into DreamerV3's observation dictionary."""

    def __init__(self, seed, hide_velocity):
        self._env = gym.make("Pendulum-v1")
        self._seed = seed
        self._hide_velocity = hide_velocity
        self._needs_reset = True

        torque_space = self._env.action_space
        self._torque_limit = torque_space.high
        self.act_space = {
            "action": elements.Space(torque_space.dtype, torque_space.shape, -1.0, 1.0),
            "reset": elements.Space(bool),
        }
        self.obs_space = {
            "state": elements.Space(np.float32, (3,), -1.0, 1.0),
            "reward": elements.Space(np.float32),
            "is_first": elements.Space(bool),
            "is_last": elements.Space(bool),
            "is_terminal": elements.Space(bool),
            "log/simulator_steps": elements.Space(np.int32, (), 0, ACTION_REPEAT + 1),
        }

    def step(self, action):
        if action["reset"] or self._needs_reset:
            observation, _ = self._env.reset(seed=self._seed)
            self._seed = None
            self._needs_reset = False
            return self._observation(observation, reward=0.0, simulator_steps=0, first=True)

        torque = self._torque_limit * action["action"]
        reward = 0.0
        for simulator_steps in range(1, ACTION_REPEAT + 1):
            observation, step_reward, terminated, truncated, _ = self._env.step(torque)
            reward += step_reward
            if terminated or truncated:
                break
        self._needs_reset = terminated or truncated
        return self._observation(
            observation, reward, simulator_steps, last=self._needs_reset, terminal=terminated,
        )

    def _observation(self, observation, reward, simulator_steps, *, first=False, last=False,
                     terminal=False):
        state = observation / OBSERVATION_SCALE
        if self._hide_velocity:
            state[2] = 0.0
        return {
            "state": state,
            "reward": np.float32(reward),
            "is_first": np.bool_(first),
            "is_last": np.bool_(last),
            "is_terminal": np.bool_(terminal),
            "log/simulator_steps": np.int32(simulator_steps),
        }

    def close(self):
        self._env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream", type=Path, required=True, help="Local DreamerV3 checkout.")
    parser.add_argument("--logdir", type=Path, required=True, help="Output directory for one run.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hide-velocity", action="store_true")
    parser.add_argument("--steps", type=int, default=10_000,
                        help="Upstream driver transitions, including episode resets.")
    parser.add_argument("--smoke", action="store_true",
                        help="Run 120 driver transitions with small training batches.")
    args = parser.parse_args()

    upstream_root = args.upstream.resolve()
    if not (upstream_root / "dreamerv3" / "main.py").is_file():
        parser.error("--upstream must point to a DreamerV3 checkout")
    if args.steps < 1:
        parser.error("--steps must be positive")

    sys.path.insert(0, str(upstream_root))
    from dreamerv3 import main as upstream

    def make_env(config, index):
        env = Pendulum(config.seed + index, hide_velocity=args.hide_velocity)
        wrappers = upstream.embodied.wrappers
        return wrappers.ClipAction(wrappers.CheckSpaces(env), "action")

    # Keep upstream training and save its final state even for runs shorter than a save interval.
    checkpoint = elements.Checkpoint(args.logdir.resolve() / "ckpt")
    upstream_make_agent = upstream.make_agent
    upstream_make_replay = upstream.make_replay
    upstream_make_logger = upstream.make_logger

    def make_agent(config):
        agent = upstream_make_agent(config)
        checkpoint.agent = agent
        return agent

    def make_replay(config, folder):
        replay = upstream_make_replay(config, folder)
        checkpoint.replay = replay
        return replay

    def make_logger(config):
        logger = upstream_make_logger(config)
        checkpoint.step = logger.step
        return logger

    upstream.make_env = make_env
    upstream.make_agent = make_agent
    upstream.make_replay = make_replay
    upstream.make_logger = make_logger
    flags = [
        "--configs", "size1m",
        "--task", "gym_Pendulum-v1_hidden_velocity" if args.hide_velocity else "gym_Pendulum-v1",
        "--logdir", str(args.logdir.resolve()),
        "--seed", str(args.seed),
        "--jax.platform", "cpu",
        "--jax.compute_dtype", "float32",
        "--logger.outputs", "jsonl",
        "--run.envs", "1",
        "--run.log_every", "-1" if args.smoke else "10",
        "--run.usage.nvsmi", "False",
        "--run.steps", str(120 if args.smoke else args.steps),
    ]
    if args.smoke:
        flags.extend([
            "--batch_size", "2",
            "--batch_length", "8",
            "--report_length", "8",
            "--run.train_ratio", "2",
        ])
    upstream.main(flags)
    checkpoint.save()


if __name__ == "__main__":
    main()
