"""Encode the shared probe dataset with a TD-MPC2 checkpoint, in the input format of linear_probe.py.

Writes LOGDIR/probe_latents/episode_XXX.npz for every recorded episode. Runs on a GPU or on the CPU.
Upstream's encoder shifts images randomly, also when acting; the shift is seeded per episode here.
"""

import argparse
from pathlib import Path

import bench
import numpy as np
import torch
from export_latents import rollouts


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = bench.load_world_model(args, device)
    files = sorted(args.data.glob("episode_*.npz"))
    if not files:
        raise SystemExit(f"No episodes in {args.data}")
    for path in files:
        with np.load(path) as data:
            episode = {k: data[k] for k in ("frames", "actions", "proprio", "policy")}
        torch.manual_seed(int(path.stem.split("_")[1]))
        with torch.no_grad():
            z = model.encode(torch.from_numpy(bench.stack_frames(episode.pop("frames"))).to(device), None)
        predicted = rollouts(model, z, torch.from_numpy(episode["actions"]).to(device), args.horizon)
        arrays = dict(z=z.cpu().numpy(), z_rollout=predicted.numpy().astype(np.float16), **episode)
        bench.atomic_write(args.logdir / "probe_latents" / path.name, lambda f: np.savez_compressed(f, **arrays))
    print(f"Encoded {len(files)} episodes into {args.logdir / 'probe_latents'} on {device}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=bench.DEFAULT_UPSTREAM)
    parser.add_argument("--horizon", type=int, default=15)
    main(parser.parse_args())
