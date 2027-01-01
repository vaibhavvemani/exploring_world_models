# Minimal changes for the Dreamer runs

All in `DreamerV3_DMC_Walker.ipynb`. No Dreamer file has been changed on this branch.

1. **Pass the seed to the environment.** Upstream calls `suite.load(domain, task)` without a seed, so
   start states differ on every run. In the cell that writes `run_dmc_dreamerv3.py`, add this right
   after the line `orig_make_logger = upstream.make_logger`:

   ```python
   from dm_control import suite
   orig_make_env = upstream.make_env

   def make_env(config, index, **overrides):
       orig_load = suite.load
       suite.load = lambda domain, task: orig_load(
           domain, task, task_kwargs={"random": config.seed + index})
       try:
           return orig_make_env(config, index, **overrides)
       finally:
           suite.load = orig_load

   upstream.make_env = make_env
   ```

2. **Pin MuJoCo.** In the install cell, replace `dm_control mujoco` with `dm_control==1.0.16 mujoco==3.1.2`, the
   versions of the TD-MPC2 runs and of the JEPA training data. Unpinned, the cell now installs MuJoCo 4.2.0. Its
   physics agree, but it draws clearly different images: 12 of 255 levels apart on average, more than two
   consecutive frames (7). Runs trained with unpinned versions saw other images than the shared probe dataset.
3. **Seeds 7, 8 and 9.** Set `SEED` and rerun the config and training cells once per seed. Each seed
   gets its own `LOGDIR` already.
4. **250k env steps.** Keep `PRESET = "demo"`. It already is 250k.
5. **Keep the final checkpoint.** The launcher already saves one at the end, but Colab deletes it with
   the session. Set `USE_GOOGLE_DRIVE = True`, and keep `ckpt/`, `config.yaml` and `scores.jsonl`.
6. **Add the Dreamer episodes to the shared probe dataset** with `collect_probe_dreamer.py`, then encode the dataset.
   Both are described in `README.md`.

With those checkpoints, final evaluation (10 full episodes) and decision time can be done afterwards. Decision
time has to be measured on the same GPU type as TD-MPC2 (A100 SXM 80GB).
