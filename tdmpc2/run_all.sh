#!/usr/bin/env bash
# Train all seeds in parallel, evaluate and export latents in parallel, then time actions alone on the GPU.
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

train() {
  "$PYTHON" "$HERE/train_tdmpc2.py" --logdir "$(dir "$1")" --seed "$1" --preset "$PRESET" >> "$(dir "$1")/train.log" 2>&1
}
analyse() {
  local D; D="$(dir "$1")"
  [ -f "$D/eval.json" ] || "$PYTHON" "$HERE/eval_tdmpc2.py" --logdir "$D" --episodes "$EVAL" || return 1
  [ -f "$D/probe.json" ] || { "$PYTHON" "$HERE/export_latents.py" --logdir "$D" --episodes "$LATENT" \
                              && "$PYTHON" "$HERE/linear_probe.py" --run "TD-MPC2=$D/latents" --out "$D"; }
}
parallel_seeds() {  # Run one stage for all seeds at once; fail if any seed fails.
  local pids=() failed=0 seed pid
  for seed in $SEEDS; do "$1" "$seed" 9>&- & pids+=($!); done
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  [ "$failed" = 0 ] || { echo "FAILED: $1 (see this output and $RUNS/*/train.log)"; exit 1; }
}

for seed in $SEEDS; do mkdir -p "$(dir "$seed")"; done
parallel_seeds train
parallel_seeds analyse

# Decision time: one run at a time, alone on the GPU, without MPS.
echo quit | nvidia-cuda-mps-control >/dev/null || true
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
for seed in $SEEDS; do
  [ -f "$(dir "$seed")/decision_time.json" ] || "$PYTHON" "$HERE/time_actions.py" --logdir "$(dir "$seed")"
done

args=(); for seed in $SEEDS; do args+=(--run "TD-MPC2=$(dir "$seed")"); done
"$PYTHON" "$HERE/plot_scores.py" --out "$RUNS/tdmpc2_${PRESET}_curve.png" "${args[@]}"
echo ALL_DONE
