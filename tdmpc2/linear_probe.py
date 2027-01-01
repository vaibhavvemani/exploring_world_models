"""Linear probe from any model's latents to the true state, at every imagination horizon.

Needs only numpy and matplotlib. Give it one folder of episode_*.npz files per trained model (format in
README.md). All folders must hold the same episodes, and the script stops if they do not, so every
model is scored on the same targets, the same starting points and the same train/test split.

  horizon 0      probe on the real latent: the best this probe can do
  imagined       probe on the latent predicted k decisions ahead
  persistence    probe on the real latent from k decisions earlier: "nothing changes"

The probe is ridge regression on real latents. Its penalty is relative to the latents' own variance and
is chosen per model on validation episodes, so a model's latent scale or size gives it no advantage.
R2 is averaged over the target values (1 = perfect). If the files name the policy that played each episode,
the same probe is also scored per policy, with errors relative to the variance of the whole test set.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PENALTIES = 10.0 ** np.arange(-7, 2)
COLORS = ["#D55E00", "#0072B2", "#009E73", "#CC79A7"]


def split(names):
    """Last 30% of the episodes (by file name) for testing; last 20% of the others pick the penalty."""
    if len(names) < 3:
        raise SystemExit(f"Need at least 3 episodes, found {len(names)}")
    n_test = min(max(1, round(0.3 * len(names))), len(names) - 2)
    rest, test = names[:-n_test], names[-n_test:]
    n_val = max(1, round(0.2 * len(rest)))
    return rest[:-n_val], rest[-n_val:], test


def load(folder, target):
    """Read and check one model's episodes; rollouts are only needed for the test episodes."""
    files = {f.name: f for f in sorted(Path(folder).glob("episode_*.npz"))}
    test, episodes = split(list(files))[2], {}
    for name, path in files.items():
        with np.load(path) as data:
            missing = {"z", "z_rollout", "actions", target} - set(data.files)
            if missing:
                raise SystemExit(f"{path} lacks {sorted(missing)}")
            e = dict(z=data["z"], truth=data[target].astype(np.float64), actions=data["actions"])
            if "policy" in data.files:
                e["policy"] = str(data["policy"])
            if name in test:
                e["rollout"] = data["z_rollout"]
        steps = len(e["actions"])
        if e["z"].ndim != 2 or len(e["z"]) != steps + 1 or len(e["truth"]) != steps + 1:
            raise SystemExit(f"{path}: z and {target} need one row per observation ({steps + 1})")
        if not np.isfinite(e["z"]).all():
            raise SystemExit(f"{path}: z has NaN or infinite values")
        if name in test:
            r = e["rollout"]
            if r.ndim != 3 or len(r) != steps or r.shape[2] != e["z"].shape[1]:
                raise SystemExit(f"{path}: z_rollout must be ({steps}, K, {e['z'].shape[1]}), got {r.shape}")
        episodes[name] = e
    return episodes


def fingerprint(episodes):
    """Identifies episodes, targets and split: equal fingerprints mean comparable results."""
    digest = hashlib.sha256()
    for name, e in episodes.items():
        digest.update(name.encode())
        for key in ("truth", "actions"):
            digest.update(np.ascontiguousarray(e[key], dtype=np.float32).tobytes())
    return digest.hexdigest()[:16]


def fit(x, y, penalties):
    """Ridge regression for several penalties from one decomposition."""
    x_mean, y_mean, y_std = x.mean(0), y.mean(0), y.std(0) + 1e-6
    u, s, vt = np.linalg.svd(x - x_mean, full_matrices=False)
    uy = u.T @ ((y - y_mean) / y_std)
    probes = []
    for penalty in penalties:
        ridge = penalty * (s ** 2).sum() / len(s)
        weights = vt.T @ (uy * (s / (s ** 2 + ridge + 1e-12))[:, None])
        probes.append(lambda new, w=weights: (new - x_mean) @ w * y_std + y_mean)
    return probes


def score(truth, predicted, variance):
    mse = ((truth - predicted) ** 2).mean(0)
    return float((1 - mse / variance).mean()), float(np.sqrt(mse / variance).mean())


def probe(episodes, horizon):
    def join(names, key):
        return np.concatenate([episodes[n][key] for n in names]).astype(np.float64)

    train, val, test = split(list(episodes))
    truth = join(val, "truth")
    candidates = fit(join(train, "z"), join(train, "truth"), PENALTIES)
    errors = [score(truth, p(join(val, "z")), truth.var(0) + 1e-6)[1] for p in candidates]
    penalty = PENALTIES[int(np.argmin(errors))]
    predict = fit(join(train + val, "z"), join(train + val, "truth"), [penalty])[0]

    variance = join(test, "truth").var(0) + 1e-6
    # Every horizon is scored on the same starting points.
    test = [(episodes[n], np.arange(len(episodes[n]["actions"]) - horizon + 1)) for n in test]
    groups = {"all": test}
    for e, s in test:
        if "policy" in e:
            groups.setdefault(e["policy"], []).append((e, s))
    rows = [dict(episodes=name, **row) for name, group in groups.items()
            for row in score_horizons(group, predict, variance, horizon)]
    return float(penalty), rows


def score_horizons(test, predict, variance, horizon):
    held = np.concatenate([predict(e["z"][s].astype(np.float64)) for e, s in test])
    rows = []
    for k in range(horizon + 1):
        truth = np.concatenate([e["truth"][s + k] for e, s in test])
        latent = np.concatenate([e["z"][s] if k == 0 else e["rollout"][s, k - 1] for e, s in test])
        if not np.isfinite(latent).all():
            raise SystemExit(f"z_rollout has NaN or infinite values at horizon {k} where a real future exists")
        r2, error = score(truth, predict(latent.astype(np.float64)), variance)
        base_r2, base_error = score(truth, held, variance)
        rows.append(dict(horizon=k, r2=r2, nrmse=error, persistence_r2=base_r2, persistence_nrmse=base_error))
    return rows


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 3.8), layout="constrained")
    for i, name in enumerate(dict.fromkeys(r["model"] for r in results)):
        runs = [[row for row in r["rows"] if row["episodes"] == "all"] for r in results if r["model"] == name]
        color, x = COLORS[i % len(COLORS)], [row["horizon"] for row in runs[0]]
        for key, style, label in (("nrmse", "-", name), ("persistence_nrmse", ":", f"{name}, persistence")):
            ax.plot(x, np.mean([[row[key] for row in rows] for rows in runs], 0), style, color=color,
                    linewidth=2 if style == "-" else 1.3, label=label)
    ax.set(title="Linear probe error on held-out episodes", xlabel="Decisions imagined ahead",
           ylabel="Error (in standard deviations)", ylim=(0, None))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=180)


def main(args):
    runs = []
    for item in args.run:
        name, _, folder = item.partition("=")
        if not folder:
            raise SystemExit(f"--run needs NAME=FOLDER, got {item}")
        runs.append((name, folder, load(folder, args.target)))
    prints = {folder: fingerprint(episodes) for _, folder, episodes in runs}
    if len(set(prints.values())) > 1:
        raise SystemExit("These folders hold different episodes, actions or targets, so the scores would "
                         f"not be comparable:\n{json.dumps(prints, indent=2)}")
    shared = min(e["rollout"].shape[1] for _, _, eps in runs for e in eps.values() if "rollout" in e)
    horizon = args.horizon or shared
    if horizon > shared:
        raise SystemExit(f"--horizon {horizon} is longer than the saved rollouts ({shared})")

    results = []
    for name, folder, episodes in runs:
        penalty, rows = probe(episodes, horizon)
        size = next(iter(episodes.values()))["z"].shape[1]
        results.append(dict(model=name, folder=str(folder), latent_size=size, penalty=penalty, rows=rows))
        print(f"{name} ({folder}), latent size {size}, penalty {penalty:g}\nepisodes horizon     R2  persistence R2")
        for r in rows:
            print(f"{r['episodes']:8s} {r['horizon']:7d} {r['r2']:6.3f} {r['persistence_r2']:15.3f}")
    train, val, test = split(list(runs[0][2]))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "probe.json").write_text(json.dumps(dict(
        target=args.target, horizon=horizon, fingerprint=next(iter(prints.values())),
        train_episodes=train, validation_episodes=val, test_episodes=test, results=results), indent=2))
    with (args.out / "probe.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, ["model", "folder", *results[0]["rows"][0]])
        writer.writeheader()
        writer.writerows(dict(model=r["model"], folder=r["folder"], **row) for r in results for row in r["rows"])
    plot(results, args.out / "probe.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", required=True, metavar="NAME=FOLDER",
                        help="Folder of episode_*.npz. Repeat per model; repeat a name for its seeds.")
    parser.add_argument("--out", type=Path, required=True, help="Folder for probe.json, probe.csv, probe.png")
    parser.add_argument("--target", default="proprio", help="Array of true states to predict")
    parser.add_argument("--horizon", type=int, help="Default: the longest that all models have")
    main(parser.parse_args())
