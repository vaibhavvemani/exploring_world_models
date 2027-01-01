"""Shared helpers: run the pinned official TD-MPC2 code without modifying it."""

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LAZY_LEGACY_OP", "0")
os.environ.setdefault("TORCHDYNAMO_INLINE_INBUILT_NN_MODULES", "1")

import numpy as np
import torch

ACTION_REPEAT = 2  # Fixed inside upstream's DMControl wrapper; same as the Dreamer notebook.
DEFAULT_UPSTREAM = Path(os.environ.get("TDMPC2_UPSTREAM", "/workspace/tdmpc2-upstream"))

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


def add_upstream(upstream):
    source = Path(upstream).resolve() / "tdmpc2"
    if not (source / "tdmpc2.py").is_file():
        raise SystemExit(f"{upstream} is not a TD-MPC2 checkout; run runpod_setup.sh first")
    sys.path.insert(0, str(source))
    return source


def make_config(upstream, logdir, seed, steps, compile=True):
    """Upstream config.yaml with only the task, observation, budget and seed changed."""
    source = add_upstream(upstream)
    import hydra
    from omegaconf import OmegaConf
    from common.parser import parse_cfg

    cfg = OmegaConf.load(source / "config.yaml")
    del cfg["defaults"]  # Only selects a SLURM launcher.
    cfg.update(
        task="walker-walk", obs="rgb", model_size=5, steps=int(steps), seed=int(seed),
        compile=bool(compile), enable_wandb=False, save_video=False, save_agent=False,
    )
    # parse_cfg asks Hydra where the program was started; we do not start through Hydra.
    hydra.utils.get_original_cwd = lambda: str(logdir)
    return parse_cfg(cfg)


def make_env_and_agent(cfg):
    """Build the env first: upstream's make_env fills in shapes that the agent needs."""
    from common.seed import set_seed
    from envs import make_env
    from tdmpc2 import TDMPC2

    set_seed(cfg.seed)
    env = make_env(cfg)
    env.action_space.seed(cfg.seed)  # Upstream leaves the random warm-up actions unseeded.
    return env, TDMPC2(cfg)


def true_state(env):
    """Simulator truth: (qpos + qvel, dm_control's 24 proprioceptive values)."""
    dm = env.unwrapped
    physics = dm.physics.get_state().astype(np.float32)
    proprio = dm.task.get_observation(dm.physics)
    proprio = np.concatenate([np.ravel(v) for v in proprio.values()]).astype(np.float32)
    return physics, proprio


def newest_frame(obs):
    """The latest 64x64x3 image out of the 9-channel frame stack."""
    return obs[-3:].permute(1, 2, 0).numpy().copy()


def stack_frames(frames, num_frames=3):
    """Rebuild upstream's stacked observations (T, 9, 64, 64) from single frames (T, 64, 64, 3)."""
    index = np.arange(len(frames))
    chw = frames.transpose(0, 3, 1, 2)
    return np.concatenate(
        [chw[np.maximum(index - lag, 0)] for lag in range(num_frames - 1, -1, -1)], axis=1)


def atomic_write(path, write):
    """Write through a temporary file so an interrupted pod never leaves a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with part.open("wb") as f:
        write(f)
    os.replace(part, path)


def write_json(path, data):
    atomic_write(path, lambda f: f.write((json.dumps(data, indent=2) + "\n").encode()))
    print(json.dumps(data, indent=2), flush=True)


def load_final(args, seed):
    """Env and agent for one finished run, restored from its final checkpoint."""
    checkpoint = args.logdir / "ckpt" / "final.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"No final checkpoint at {checkpoint}; has training finished?")
    cfg = make_config(args.upstream, args.logdir, seed, steps=1)
    env, agent = make_env_and_agent(cfg)
    agent.load(checkpoint)
    agent.model.eval()
    return env, agent


def load_world_model(args, device):
    """Only the world model of a finished run, without the planner; also works on the CPU."""
    cfg = make_config(args.upstream, args.logdir, seed=0, steps=1, compile=False)
    from common.layers import api_model_conversion
    from common.world_model import WorldModel
    from envs import make_env

    make_env(cfg)  # Fills in the shapes that the model needs.
    model = WorldModel(cfg).to(device)
    state = torch.load(args.logdir / "ckpt" / "final.pt", map_location=device, weights_only=False)["model"]
    model.load_state_dict(api_model_conversion(model.state_dict(), state))
    return model.eval()


def act(agent, obs, t0, eval_mode):
    torch.compiler.cudagraph_mark_step_begin()
    return agent.act(obs, t0=t0, eval_mode=eval_mode)
