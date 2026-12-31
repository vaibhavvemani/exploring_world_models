"""Train official TD-MPC2 on walker_walk from pixels and log in the Dreamer notebook's format.

    python tdmpc2/train_tdmpc2.py --logdir /workspace/runs/dmc_walker_walk_size5m_demo_seed7 --seed 7

Rerun the same command to resume after an interruption. The training loop follows upstream's
trainer/online_trainer.py (MIT, Nicklas Hansen), without periodic evaluation.
"""

import argparse
import csv
import json
from pathlib import Path
import random
import time

import bench  # Sets environment variables; keep before torch.
import numpy as np
import torch

PRESETS = {  # steps are agent decisions; env steps = 2 * decisions.
    "smoke": {"steps": 4_000, "save_every": 2},
    "demo": {"steps": 125_000, "save_every": 20},  # 250k env steps, like Dreamer's "demo" preset.
}
LOSSES = {
    "consistency_loss": "train/loss/consistency", "reward_loss": "train/loss/rew",
    "value_loss": "train/loss/value", "pi_loss": "train/loss/policy",
    "total_loss": "train/loss/total", "grad_norm": "train/opt/grad_norm",
    "pi_entropy": "train/pi_entropy", "pi_scale": "train/pi_scale",
}


def append_jsonl(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def keep_until(path, env_step):
    """Drop log rows written after the checkpoint we resume from."""
    if path.exists():
        rows = [line for line in path.read_text().splitlines() if line.strip()]
        rows = [line for line in rows if json.loads(line)["step"] <= env_step]
        bench.atomic_write(path, lambda f: f.write("".join(r + "\n" for r in rows).encode()))


def export_csv(logdir):
    """Same columns and rounding as the Dreamer notebook's dreamerv3_scores.csv."""
    rows = [json.loads(line) for line in (logdir / "scores.jsonl").read_text().splitlines()]
    with (logdir / "tdmpc2_scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["env_step", "episode_score"])
        for row in rows:
            writer.writerow([int(row["step"]), f"{row['episode/score']:.4f}"])


class Episode:
    """One episode: upstream's replay format plus single frames and simulator truth for disk."""

    def __init__(self, env):
        self.env = env
        self.obs = env.reset()
        self.stacks, self.frames, self.truth = [self.obs], [bench.newest_frame(self.obs)], []
        self.truth.append(bench.true_state(env))
        self.actions, self.rewards = [], []

    def step(self, action):
        self.obs, reward, done, info = self.env.step(action)
        if info["terminated"]:
            raise ValueError("walker_walk should never terminate early")
        self.stacks.append(self.obs)
        self.frames.append(bench.newest_frame(self.obs))
        self.truth.append(bench.true_state(self.env))
        self.actions.append(action)
        self.rewards.append(reward)
        return done

    def arrays(self):
        physics, proprio = zip(*self.truth)
        return dict(
            frames=np.stack(self.frames), actions=torch.stack(self.actions).numpy(),
            rewards=torch.stack(self.rewards).numpy(),
            physics_state=np.stack(physics), proprio=np.stack(proprio))


def to_tensordict(obs, actions, rewards):
    """Upstream's to_td for a whole episode: row 0 is the reset, with NaN action and reward."""
    from tensordict.tensordict import TensorDict
    nan_action = torch.full((1, actions.shape[1]), float("nan"))
    nan = torch.full((1,), float("nan"))
    return TensorDict(dict(
        obs=obs, action=torch.cat([nan_action, actions]), reward=torch.cat([nan, rewards]),
        terminated=torch.cat([nan, torch.zeros_like(rewards)])), batch_size=(len(obs),))


def rng_state(env):
    return dict(
        torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), numpy=np.random.get_state(),
        python=random.getstate(), env=env.unwrapped.task.random.get_state(),
        actions=env.action_space.np_random.bit_generator.state)


def set_rng_state(env, state):
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    env.unwrapped.task.random.set_state(state["env"])
    env.action_space.np_random.bit_generator.state = state["actions"]


def save_resume(path, agent, env, step, episode, seconds):
    state = dict(
        model=agent.model.state_dict(), optim=agent.optim.state_dict(),
        pi_optim=agent.pi_optim.state_dict(), scale=agent.scale.state_dict(),
        rng=rng_state(env), step=step, episode=episode, seconds=seconds)
    bench.atomic_write(path, lambda f: torch.save(state, f))


def load_resume(path, logdir, agent, env, buffer):
    state = torch.load(path, map_location="cpu", weights_only=False)
    for index in range(state["episode"]):  # The replay dump doubles as the saved buffer.
        with np.load(logdir / "replay" / f"episode_{index:05d}.npz") as ep:
            obs = torch.from_numpy(bench.stack_frames(ep["frames"]))
            buffer.add(to_tensordict(
                obs, torch.from_numpy(ep["actions"]), torch.from_numpy(ep["rewards"])))
    agent.model.load_state_dict(state["model"])
    agent.optim.load_state_dict(state["optim"])
    agent.pi_optim.load_state_dict(state["pi_optim"])
    agent.scale.load_state_dict(state["scale"])
    set_rng_state(env, state["rng"])
    return state["step"], state["episode"], state["seconds"]


def train(args):
    logdir = args.logdir.resolve()
    done_path, resume_path = logdir / "done.json", logdir / "ckpt" / "resume.pt"
    if done_path.exists():
        print(f"{logdir} is already finished")
        return
    logdir.mkdir(parents=True, exist_ok=True)
    preset = PRESETS[args.preset]
    total_steps = args.steps or preset["steps"]

    cfg = bench.make_config(args.upstream, logdir, args.seed, total_steps, not args.no_compile)
    env, agent = bench.make_env_and_agent(cfg)
    if total_steps % cfg.episode_length:
        raise SystemExit(f"--steps must be a multiple of {cfg.episode_length} (whole episodes)")
    from common.buffer import Buffer
    from omegaconf import OmegaConf
    buffer = Buffer(cfg)
    settings = {k: v for k, v in vars(cfg).items() if v != "???"}
    settings.update(work_dir=str(cfg.work_dir), obs_shape={k: list(v) for k, v in cfg.obs_shape.items()},
                    action_repeat=bench.ACTION_REPEAT, env_steps=total_steps * bench.ACTION_REPEAT)
    OmegaConf.save(OmegaConf.create(settings), logdir / "config.yaml")

    step, episode_index, seconds = 0, 0, 0.0
    if resume_path.exists():
        step, episode_index, seconds = load_resume(resume_path, logdir, agent, env, buffer)
        print(f"Resuming at decision {step:,} (episode {episode_index})", flush=True)
    scores_path, metrics_path = logdir / "scores.jsonl", logdir / "metrics.jsonl"
    for path in (scores_path, metrics_path):
        keep_until(path, step * bench.ACTION_REPEAT)

    while step < total_steps:
        started, first_step = time.time(), step
        episode, done, losses = Episode(env), False, {}
        while not done:
            if step > cfg.seed_steps:
                action = bench.act(agent, episode.obs, t0=not episode.actions, eval_mode=False)
            else:
                action = env.rand_act()
            done = episode.step(action)
            if step >= cfg.seed_steps:
                updates = cfg.seed_steps if step == cfg.seed_steps else 1
                for _ in range(updates - 1):
                    agent.update(buffer)
                metrics = agent.update(buffer)
                if done:
                    losses = {LOSSES[k]: float(v) for k, v in metrics.items() if k in LOSSES}
                # Keeping these tensors alive makes torch.compile's bookkeeping several times slower.
                del metrics
            step += 1

        if not all(np.isfinite(v) for v in losses.values()):
            raise FloatingPointError(f"Non-finite training metric at decision {step}: {losses}")
        actions, rewards = torch.stack(episode.actions), torch.stack(episode.rewards)
        buffer.add(to_tensordict(torch.stack(episode.stacks), actions, rewards))
        bench.atomic_write(logdir / "replay" / f"episode_{episode_index:05d}.npz",
                           lambda f: np.savez_compressed(f, **episode.arrays()))
        episode_index += 1

        elapsed = time.time() - started
        seconds += elapsed
        env_step, score = step * bench.ACTION_REPEAT, float(rewards.sum())
        append_jsonl(scores_path, {"step": env_step, "episode/score": score})
        append_jsonl(metrics_path, {
            "step": env_step, "episode/score": score, "episode/length": float(len(actions) + 1),
            **losses, "fps/env_steps": (step - first_step) * bench.ACTION_REPEAT / elapsed,
            "time/train_seconds": seconds})
        print(f"seed {args.seed} | env step {env_step:7,} | return {score:6.1f} | "
              f"{(step - first_step) / elapsed:5.1f} decisions/s", flush=True)
        if episode_index % preset["save_every"] == 0 or step >= total_steps:
            save_resume(resume_path, agent, env, step, episode_index, seconds)
        if args.stop_after and episode_index >= args.stop_after:
            print("Stopped early on request (--stop-after)")
            return

    bench.atomic_write(logdir / "ckpt" / "final.pt", agent.save)
    export_csv(logdir)
    bench.write_json(done_path, {
        "seed": args.seed, "env_steps": step * bench.ACTION_REPEAT, "episodes": episode_index,
        "train_hours": round(seconds / 3600, 3),
        "peak_gpu_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logdir", type=Path, required=True, help="Output directory for one run.")
    parser.add_argument("--upstream", type=Path, default=bench.DEFAULT_UPSTREAM)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--preset", choices=PRESETS, default="demo")
    parser.add_argument("--steps", type=int, help="Agent decisions (env steps / 2); overrides the preset.")
    parser.add_argument("--no-compile", action="store_true", help="Skip torch.compile (slower).")
    parser.add_argument("--stop-after", type=int, help="Stop after this many episodes (tests resume).")
    train(parser.parse_args())
