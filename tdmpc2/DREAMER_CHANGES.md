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

2. **Seeds 7, 8 and 9.** Set `SEED` and rerun the config and training cells once per seed. Each seed
   gets its own `LOGDIR` already.
3. **250k env steps.** Keep `PRESET = "demo"`. It already is 250k.
4. **Keep the final checkpoint.** The launcher already saves one at the end, but Colab deletes it with
   the session. Set `USE_GOOGLE_DRIVE = True`, and keep `ckpt/`, `config.yaml` and `scores.jsonl`.

With those checkpoints, final evaluation (10 full episodes), decision time and latent export can be done
afterwards. Decision time has to be measured on the same GPU type as TD-MPC2 (A100 SXM 80GB). If the
latents are saved in the format described in `export_latents.py`, `linear_probe.py` scores them unchanged.
