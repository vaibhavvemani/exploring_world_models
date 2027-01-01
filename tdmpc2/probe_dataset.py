"""The shared probe dataset: 30 recorded walker_walk episodes that every model is tested on.

Needs only numpy and dm_control (no torch, no jax), so it runs in the TD-MPC2, Dreamer and JEPA setups.

  python probe_dataset.py random --data DIR     record the 10 random-policy episodes
  python probe_dataset.py check  --data DIR     check every file and show which slots are still empty
  python probe_dataset.py zip    --data DIR     check, then write DIR.zip for sharing

Slots: episode_000, 003, ... random policy; 001, 004, ... TD-MPC2; 002, 005, ... Dreamer.
Because the policies alternate, the test episodes (021-029) hold 3 of each, and the random and TD-MPC2
episodes in the test set stay the same when the Dreamer episodes are added.
The file format is in README.md.
"""

import argparse
import os
from pathlib import Path
import zipfile

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

POLICIES = ("random", "tdmpc2", "dreamer")
PER_POLICY = 10
DECISIONS, ACTION_REPEAT, SIZE, CAMERA = 500, 2, 64, 0
MUJOCO = "3.1.2"  # The version TD-MPC2 was trained with. Other versions draw visibly different images.
ENV_SEED = 5000  # Plus the slot number. No training or evaluation run uses these seeds.
FORMAT = dict(
    frames=((DECISIONS + 1, SIZE, SIZE, 3), np.uint8), actions=((DECISIONS, 6), np.float32),
    rewards=((DECISIONS,), np.float32), physics_state=((DECISIONS + 1, 18), np.float64),
    proprio=((DECISIONS + 1, 24), np.float32), policy=((), None), env_seed=((), np.int64))


def slots(policy):
    return [POLICIES.index(policy) + len(POLICIES) * i for i in range(PER_POLICY)]


def slot_path(folder, slot):
    return Path(folder) / f"episode_{slot:03d}.npz"


def record(act, policy, env_seed):
    """Play one episode. act(frames, rewards) gets everything seen so far and returns 6 values in [-1, 1]."""
    import mujoco
    from dm_control import suite
    if mujoco.__version__ != MUJOCO:
        raise SystemExit(f"MuJoCo {mujoco.__version__} draws different images than {MUJOCO}, which the dataset "
                         f"uses. Install mujoco=={MUJOCO} dm_control==1.0.16 in this environment first.")
    env = suite.load("walker", "walk", task_kwargs={"random": env_seed})
    env.reset()
    frames, actions, rewards, physics, proprio = [], [], [], [], []

    def observe():
        frames.append(env.physics.render(height=SIZE, width=SIZE, camera_id=CAMERA).copy())
        physics.append(env.physics.get_state().copy())
        proprio.append(np.concatenate([np.ravel(v) for v in env.task.get_observation(env.physics).values()]))

    observe()
    for _ in range(DECISIONS):
        action = np.clip(np.asarray(act(frames, rewards), np.float32), -1, 1)
        rewards.append(sum(env.step(action.astype(np.float64)).reward for _ in range(ACTION_REPEAT)))
        actions.append(action)
        observe()
    return dict(
        frames=np.stack(frames), actions=np.stack(actions), rewards=np.array(rewards, np.float32),
        physics_state=np.stack(physics), proprio=np.stack(proprio).astype(np.float32),
        policy=np.array(policy), env_seed=np.int64(env_seed))


def fill_slots(folder, policy, start_episode):
    """Record the policy's empty slots. start_episode(slot) returns a fresh act function."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    for slot in slots(policy):
        path = slot_path(folder, slot)
        if path.exists():
            print(f"{path.name} exists, skipped", flush=True)
            continue
        episode = record(start_episode(slot), policy, ENV_SEED + slot)
        part = path.with_suffix(".part")
        with part.open("wb") as f:
            np.savez_compressed(f, **episode)
        os.replace(part, path)
        print(f"{path.name}: {policy}, return {episode['rewards'].sum():.1f}", flush=True)


def random_policy(slot):
    rng = np.random.default_rng(slot)
    return lambda frames, rewards: rng.uniform(-1, 1, 6)


def check(folder):
    """Raise on any wrong file; return the files that are there."""
    found = []
    for slot in range(len(POLICIES) * PER_POLICY):
        path, policy = slot_path(folder, slot), POLICIES[slot % len(POLICIES)]
        if not path.exists():
            continue
        with np.load(path) as data:
            for key, (shape, dtype) in FORMAT.items():
                if key not in data.files:
                    raise SystemExit(f"{path} lacks {key}")
                value = data[key]
                if value.shape != shape or (dtype and value.dtype != dtype):
                    raise SystemExit(f"{path}: {key} is {value.dtype} {value.shape}")
                if value.dtype.kind == "f" and not np.isfinite(value).all():
                    raise SystemExit(f"{path}: {key} has NaN or infinite values")
            if str(data["policy"]) != policy or data["env_seed"] != ENV_SEED + slot:
                raise SystemExit(f"{path} does not belong in this slot")
        found.append(path)
    for policy in POLICIES:
        count = sum(slot_path(folder, s) in found for s in slots(policy))
        print(f"{policy:8s} {count}/{PER_POLICY} episodes")
    print(f"{sum(p.stat().st_size for p in found) / 1e6:.1f} MB")
    return found


def main(args):
    if args.command == "random":
        fill_slots(args.data, "random", random_policy)
    files = check(args.data)
    if args.command == "zip":
        out = args.data.with_name(args.data.name + ".zip")
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:  # The .npz files are compressed already.
            for path in files:
                z.write(path, f"{args.data.name}/{path.name}")
        print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("random", "check", "zip"))
    parser.add_argument("--data", type=Path, required=True, help="Folder of the dataset")
    main(parser.parse_args())
