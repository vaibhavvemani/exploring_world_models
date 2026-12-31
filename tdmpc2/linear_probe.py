"""Linear probe from latent to true state, and how its error grows with the imagination horizon.

Reads only the .npz files described in export_latents.py, so any model that writes that format
can be scored the same way. The probe is fitted on real latents z from the training episodes and
tested on other episodes. R2 is averaged over the 24 proprioceptive values (1 = perfect).

  horizon 0      probe on the real latent: the best this probe can do
  imagined       probe on the latent predicted k steps ahead
  persistence    probe on the real latent from k steps earlier: "nothing changes"
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def fit_ridge(x, y, penalty):
    x_mean, y_mean, y_std = x.mean(0), y.mean(0), y.std(0) + 1e-6
    xc, yc = x - x_mean, (y - y_mean) / y_std
    weights = np.linalg.solve(xc.T @ xc + penalty * len(x) * np.eye(x.shape[1]), xc.T @ yc)
    return lambda new: (new - x_mean) @ weights * y_std + y_mean


def score(truth, predicted, variance):
    mse = ((truth - predicted) ** 2).mean(0)
    return float((1 - mse / variance).mean()), float(np.sqrt(mse / variance).mean())


def probe(folder, test_fraction=0.3, penalty=1e-4):
    files = sorted(Path(folder).glob("episode_*.npz"))
    if len(files) < 2:
        raise SystemExit(f"Need at least 2 episodes in {folder}")
    episodes = [{k: np.load(f)[k].astype(np.float64) for k in ("z", "z_rollout", "proprio")} for f in files]
    n_test = min(max(1, round(len(files) * test_fraction)), len(files) - 1)
    train, test = episodes[:-n_test], episodes[-n_test:]
    predict = fit_ridge(np.concatenate([e["z"] for e in train]),
                        np.concatenate([e["proprio"] for e in train]), penalty)
    horizon = test[0]["z_rollout"].shape[1]
    # Every horizon is scored on the same starting points.
    starts = [np.arange(len(e["z_rollout"]) - horizon + 1) for e in test]
    variance = np.concatenate([e["proprio"] for e in test]).var(0) + 1e-6
    held = np.concatenate([predict(e["z"][s]) for e, s in zip(test, starts)])
    rows = []
    for k in range(horizon + 1):
        truth = np.concatenate([e["proprio"][s + k] for e, s in zip(test, starts)])
        latent = [e["z"][s] if k == 0 else e["z_rollout"][s, k - 1] for e, s in zip(test, starts)]
        r2, rmse = score(truth, predict(np.concatenate(latent)), variance)
        base_r2, base_rmse = score(truth, held, variance)
        rows.append(dict(horizon=k, r2=r2, nrmse=rmse, persistence_r2=base_r2, persistence_nrmse=base_rmse))
    return rows, len(train), n_test


def main(args):
    rows, n_train, n_test = probe(args.logdir / "latents")
    with (args.logdir / "probe.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (args.logdir / "probe.json").write_text(json.dumps(
        dict(train_episodes=n_train, test_episodes=n_test, rows=rows), indent=2))
    print("horizon    R2  persistence R2")
    for r in rows:
        print(f"{r['horizon']:7d} {r['r2']:5.3f} {r['persistence_r2']:15.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 3.8), layout="constrained")
    ax.plot([r["horizon"] for r in rows], [r["nrmse"] for r in rows], color="#D55E00", linewidth=2, label="Imagined latent")
    ax.plot([r["horizon"] for r in rows], [r["persistence_nrmse"] for r in rows], "--", color="#787878", label="Persistence")
    ax.set(title="Linear probe error on held-out episodes", xlabel="Decisions imagined ahead",
           ylabel="Error (in standard deviations)", ylim=(0, None))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend()
    fig.savefig(args.logdir / "probe.png", dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logdir", type=Path, required=True)
    main(parser.parse_args())
