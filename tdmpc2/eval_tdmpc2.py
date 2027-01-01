"""Final evaluation: full episodes with the planner in eval mode, plus a 256x256 video."""

import argparse
from pathlib import Path

import bench
import imageio.v2 as imageio
import numpy as np


def main(args):
    env, agent = bench.load_final(args, args.eval_seed)
    camera, returns, frames = env.unwrapped.physics, [], []
    for episode in range(args.episodes):
        obs, done, total, t = env.reset(), False, 0.0, 0
        while not done:
            if episode == 0:
                frames.append(camera.render(height=256, width=256, camera_id=0))
            obs, reward, done, _ = env.step(bench.act(agent, obs, t0=t == 0, eval_mode=True))
            total += float(reward)
            t += 1
        returns.append(total)
        print(f"Episode {episode + 1}/{args.episodes}: return {total:.1f} ({t} decisions)", flush=True)
    videos = args.logdir / "videos"
    videos.mkdir(exist_ok=True)
    imageio.mimsave(videos / "eval_tdmpc2.mp4", frames, fps=25)
    imageio.mimsave(videos / "eval_tdmpc2.gif", frames[:250:2], fps=12, loop=0)
    bench.write_json(args.logdir / "eval.json", {
        "episodes": len(returns), "eval_seed": args.eval_seed, "eval/score_mean": float(np.mean(returns)),
        "eval/score_std": float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0,
        "eval/scores": returns})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=bench.DEFAULT_UPSTREAM)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--eval-seed", type=int, default=1000, help="Start states; same for every run.")
    main(parser.parse_args())
