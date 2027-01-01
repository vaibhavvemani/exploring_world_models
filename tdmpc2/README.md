# TD-MPC2 on `walker_walk` from pixels

Runs the official [TD-MPC2](https://github.com/nicklashansen/tdmpc2) code (MIT, pinned commit
`332f19e4aba4bffe2dc736f45ea7f7bdc585903a`) without modifying it, on the same task as
`DreamerV3_DMC_Walker.ipynb`, with logs in the same format. Hyperparameters are upstream's defaults.

| Setting | Value |
| --- | --- |
| Task | `walker_walk`, 64×64 RGB, camera 0, action repeat 2, 1,000 env steps per episode |
| Budget | 250,000 env steps = **125,000 decisions** (upstream's `steps` counts decisions) |
| Seeds | 7, 8, 9 (environment, warm-up actions and network are all seeded) |
| Model | upstream's default 5M size |

Differences from the Dreamer runs, all of them defaults of the two methods: TD-MPC2 stacks 3 frames
because it has no memory, uses 1 environment instead of 4, and makes one update per decision
(Dreamer: about one per 4 decisions).

## Reproduce on RunPod

Pod: 1× A100 SXM 80GB (Secure Cloud), image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 40 GB
container disk, a 20 GB network volume at `/workspace`, and the variable
`NVIDIA_DRIVER_CAPABILITIES=all` (needed for GPU rendering). Put this repo in `/workspace/code`, then:

```bash
cd /workspace/code
bash tdmpc2/runpod_setup.sh                                               # once per new pod
PRESET=smoke bash tdmpc2/run_all.sh                                       # short end-to-end test
nohup bash tdmpc2/run_all.sh > /workspace/run_all.log 2>&1 &              # full runs, 3 seeds in parallel
tail -n 2 /workspace/runs/*demo*/train.log                                # progress
```

If anything interrupts it, run the same `run_all.sh` command again. Finished parts are skipped and
training resumes from the last checkpoint (every 20 episodes).
A resumed run continues correctly but not bit for bit: its later returns differ slightly from an
uninterrupted run.

Measured on this pod with 3 seeds in parallel: about 32 decisions/s per seed, so a bit over 1 hour for the
full budget. The script uses NVIDIA MPS for the parallel stages and turns it off for decision timing.

## Results (250k env steps, seeds 7, 8, 9)

| | Seed 7 | Seed 8 | Seed 9 | Mean ± std over seeds |
| --- | --- | --- | --- | --- |
| Training return, last 10 episodes | 896.9 | 852.2 | 881.7 | 876.9 ± 22.7 |
| Final evaluation, 10 episodes | 924.0 | 900.2 | 922.5 | 915.6 ± 13.3 |
| Probe R², horizon 1 / 3 / 5 | 0.71 / 0.66 / 0.60 | 0.71 / 0.67 / 0.62 | 0.70 / 0.66 / 0.61 | |
| Probe R², horizon 10 / 15 | 0.32 / -0.13 | 0.31 / -0.61 | 0.36 / -0.19 | |

Decision time: 3.6 ms per action on an A100 SXM 80GB, with full MPPI planning (`mpc: true`, 6 iterations,
512 samples, horizon 3) and `torch.compile`; image encoding and the copy to and from the GPU are included. Training time: 1.13 hours for the 3 seeds in
parallel, with 5.2 GB peak GPU memory per seed.

## Single steps

```bash
PY=/opt/venv-tdmpc2/bin/python; D=/workspace/runs/dmc_walker_walk_size5m_demo_seed7
$PY tdmpc2/train_tdmpc2.py   --logdir $D --seed 7
$PY tdmpc2/eval_tdmpc2.py    --logdir $D      # 10 full episodes + 256×256 video
$PY tdmpc2/time_actions.py   --logdir $D      # 1,000 actions; refuses to run next to other runs
$PY tdmpc2/export_latents.py --logdir $D      # 20 episodes, 1-15 step rollouts
$PY tdmpc2/linear_probe.py   --run TD-MPC2=$D/latents --out $D
$PY tdmpc2/plot_scores.py --out curves.png --run TD-MPC2=$D --run DreamerV3=path/to/dreamer/logdir
```

## Outputs in each run folder

| File | Content |
| --- | --- |
| `scores.jsonl`, `metrics.jsonl` | Same keys as Dreamer: `step` (env steps), `episode/score`, `train/loss/...` |
| `tdmpc2_scores.csv` | `env_step,episode_score`, like `dreamerv3_scores.csv` |
| `ckpt/final.pt` | Final weights, loadable by upstream. `ckpt/resume.pt` is only for resuming |
| `eval.json`, `videos/` | Final evaluation |
| `decision_time.json` | Seconds per action |
| `latents/*.npz`, `probe.csv`, `probe.png` | Latents, true states, rollouts, probe error per horizon |
| `replay/episode_*.npz` | All training data, for the JEPA model |

Each replay episode holds `frames` (501, 64, 64, 3) uint8, `actions` (500, 6), `rewards` (500,),
`physics_state` (501, 18) and `proprio` (501, 24). `actions[t]` leads from `frames[t]` to `frames[t+1]`.

## Linear probe for any model

`linear_probe.py` needs only numpy and matplotlib. It compares models on identical episodes, targets and
train/test split:

```bash
python tdmpc2/linear_probe.py --out probe_all \
  --run TD-MPC2=path/to/tdmpc2/latents --run DreamerV3=path/to/dreamer/latents --run JEPA=path/to/jepa/latents
```

Repeat a name to add more seeds of that model; the plot then shows their mean.

### Input format

One folder per trained model, one `episode_XXX.npz` per episode, with the same file names for every model.
For an episode of T decisions, latent size D and longest horizon K:

| Array | Shape | Content |
| --- | --- | --- |
| `z` | (T+1, D) | Latent of each real observation. `z[t]` may use frames up to `t` and actions before `t` |
| `z_rollout` | (T, K, D) | `z_rollout[t, k-1]` predicts `z[t+k]` from `z[t]` and `actions[t:t+k]`, without seeing later frames. NaN where `t+k > T` |
| `actions` | (T, 6) | Copied unchanged from the shared episodes |
| `proprio` | (T+1, 24) | True states, copied unchanged from the shared episodes |

D may differ between models. K may too: the longest horizon that all models have is used, or `--horizon`.
For DreamerV3, join the deterministic and stochastic state into one vector per step. Other arrays are ignored.

### What is the same for every model

- **Episodes and targets:** the script compares actions and true states and stops if any folder differs.
  `probe.json` stores a fingerprint; two results are comparable if target, horizon and fingerprint match.
- **Split:** by file name. The last 30% of the episodes are the test set (6 of 20). The last 20% of the rest
  choose the ridge penalty, and the probe is then refitted on all non-test episodes.
- **Latent scale:** the penalty is relative to the latents' variance, so scale does not matter.

### The shared episodes

All models must encode the *same* recorded episodes, not episodes they play themselves. Use one fixed
`latents/` folder, such as the one of seed 7: its `actions`, `proprio` and `physics_state` define the episodes.
It holds no images. Re-render them by setting `physics_state[t]` in dm_control's `walker`/`walk` and calling
`render(64, 64, camera_id=0)`. Do not use the replay data for this, because JEPA trains on it.

The probe results above are per seed, each on that seed's own 20 episodes. For the comparison, seeds 8 and 9
still have to be encoded on the shared episodes. Episodes played by TD-MPC2 may also favour TD-MPC2.

## Reading the probe

- TD-MPC2 trains its latent rollouts 3 steps ahead. Steps 4-15 go beyond what it was trained for.
- The probe predicts `proprio`, not `physics_state`: the horizontal position in `physics_state` cannot
  be seen, because the camera follows the walker.
- Upstream's encoder applies a random image shift at all times, also when acting. The latents include it.
