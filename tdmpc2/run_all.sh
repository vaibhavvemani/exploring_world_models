#!/usr/bin/env bash
# Train all seeds in parallel, then evaluate, time (alone on the GPU) and export latents.
#   bash tdmpc2/run_all.sh            full runs: 250k env steps, seeds 7 8 9
#   PRESET=smoke bash tdmpc2/run_all.sh
# Rerun the same command after an interruption: finished parts are skipped, training resumes.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${VENV:-/opt/venv-tdmpc2}/bin/python"
PRESET="${PRESET:-demo}"
SEEDS="${SEEDS:-7 8 9}"
RUNS="${RUNS:-/workspace/runs}"
export TDMPC2_UPSTREAM="${TDMPC2_UPSTREAM:-/workspace/tdmpc2-upstream}" MUJOCO_GL=egl
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" PYTHONUNBUFFERED=1
if [ "$PRESET" = smoke ]; then EVAL=2; LATENT=3; else EVAL=10; LATENT=20; fi

exec 9>/tmp/tdmpc2_run_all.lock
flock -n 9 || { echo "run_all.sh is already running"; exit 1; }
dir() { echo "$RUNS/dmc_walker_walk_size5m_${PRESET}_seed$1"; }

# MPS lets the parallel runs use the GPU at the same time instead of taking turns.
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
pgrep -x nvidia-cuda-mps >/dev/null || pgrep -f nvidia-cuda-mps-control >/dev/null || nvidia-cuda-mps-control -d 9>&-

pids=()
for seed in $SEEDS; do
  mkdir -p "$(dir "$seed")"
  "$PYTHON" "$HERE/train_tdmpc2.py" --logdir "$(dir "$seed")" --seed "$seed" --preset "$PRESET" \
    >> "$(dir "$seed")/train.log" 2>&1 9>&- &
  pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[ "$failed" = 0 ] || { echo "TRAINING_FAILED: see $RUNS/*/train.log"; exit 1; }

for seed in $SEEDS; do
  D="$(dir "$seed")"
  [ -f "$D/eval.json" ] || "$PYTHON" "$HERE/eval_tdmpc2.py" --logdir "$D" --episodes "$EVAL"
  [ -f "$D/decision_time.json" ] || "$PYTHON" "$HERE/time_actions.py" --logdir "$D"
  [ -f "$D/probe.json" ] || { "$PYTHON" "$HERE/export_latents.py" --logdir "$D" --episodes "$LATENT"
                              "$PYTHON" "$HERE/linear_probe.py" --logdir "$D"; }
done
args=(); for seed in $SEEDS; do args+=(--run "TD-MPC2=$(dir "$seed")"); done
"$PYTHON" "$HERE/plot_scores.py" --out "$RUNS/tdmpc2_${PRESET}_curve.png" "${args[@]}"
echo ALL_DONE
