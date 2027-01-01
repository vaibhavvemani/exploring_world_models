"""Save latents, simulator truth and 1..K step latent rollouts, one .npz per evaluation episode.

For an episode of T decisions:
  z              (T+1, D)     encoder output for every real observation
  z_rollout      (T, K, D)    [t, k-1] predicts z[t+k] from z[t] and the actions really taken; NaN past the end
  actions        (T, A)       rewards (T,)
  physics_state  (T+1, 18)    qpos + qvel
  proprio        (T+1, 24)    dm_control's orientations, height and velocity
"""

import argparse
from pathlib import Path

import bench
import numpy as np
import torch


@torch.no_grad()
def rollouts(model, z, actions, horizon):
    steps, out = len(actions), torch.full((len(actions), horizon, z.shape[1]), float("nan"))
    current = z[:-1]
    for k in range(horizon):
        valid = steps - k  # Starting points that still have a real action k steps later.
        current = model.next(current[:valid], actions[k:], None)
        out[:valid, k] = current.cpu()
    return out


def main(args):
    env, agent = bench.load_final(args, args.eval_seed)
    outdir = args.logdir / "latents"
    for index in range(args.episodes):
        obs, done, observations, truth, actions, rewards = env.reset(), False, [], [], [], []
        observations.append(obs)
        truth.append(bench.true_state(env))
        while not done:
            action = bench.act(agent, obs, t0=not actions, eval_mode=True)
            obs, reward, done, _ = env.step(action)
            observations.append(obs)
            truth.append(bench.true_state(env))
            actions.append(action)
            rewards.append(float(reward))
        with torch.no_grad():
            z = agent.model.encode(torch.stack(observations).to(agent.device), None)
        taken = torch.stack(actions).to(agent.device)
        predicted = rollouts(agent.model, z, taken, args.horizon)
        physics, proprio = zip(*truth)
        arrays = dict(
            z=z.cpu().numpy(), z_rollout=predicted.numpy().astype(np.float16), actions=taken.cpu().numpy(),
            rewards=np.array(rewards, np.float32), physics_state=np.stack(physics), proprio=np.stack(proprio))
        bench.atomic_write(outdir / f"episode_{index:03d}.npz", lambda f: np.savez_compressed(f, **arrays))
        print(f"Episode {index + 1}/{args.episodes}: return {sum(rewards):.1f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=bench.DEFAULT_UPSTREAM)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--eval-seed", type=int, default=3000)
    main(parser.parse_args())
