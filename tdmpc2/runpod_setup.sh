#!/usr/bin/env bash
# Prepare a RunPod pod: system libraries, Python 3.11 env, pinned upstream code, GPU rendering check.
# Safe to rerun. The env sits on the pod's own fast disk, so run this once on every new pod.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-/opt/venv-tdmpc2}"
export TDMPC2_UPSTREAM="${TDMPC2_UPSTREAM:-/workspace/tdmpc2-upstream}" MUJOCO_GL=egl
# RunPod images put the uv cache on the network volume, which is slow for many small files.
export UV_CACHE_DIR=/root/.cache/uv
COMMIT=332f19e4aba4bffe2dc736f45ea7f7bdc585903a

apt-get update -qq
apt-get install -y -qq --no-install-recommends libegl1 libgl1 libglvnd0 libgles2 git procps >/dev/null
# Containers sometimes lack the file that points EGL to the NVIDIA driver.
ICD=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
[ -f "$ICD" ] || { mkdir -p "$(dirname "$ICD")"; echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > "$ICD"; }

command -v uv >/dev/null || pip install -q uv
[ -x "$VENV/bin/python" ] || uv venv -q --python 3.11 "$VENV"
uv pip install -q --python "$VENV/bin/python" -r "$HERE/requirements-tdmpc2.txt"

[ -d "$TDMPC2_UPSTREAM/.git" ] || git clone -q https://github.com/nicklashansen/tdmpc2.git "$TDMPC2_UPSTREAM"
git -C "$TDMPC2_UPSTREAM" checkout -q "$COMMIT"

"$VENV/bin/python" - <<'PY'
import time, torch
from dm_control import suite
from OpenGL import GL
assert torch.cuda.is_available(), "PyTorch sees no GPU"
env = suite.load("walker", "walk")
env.reset(); env.physics.render(64, 64, camera_id=0)
renderer = GL.glGetString(GL.GL_RENDERER)
start = time.time()
for _ in range(300): env.physics.render(64, 64, camera_id=0)
print("torch", torch.__version__, "|", torch.cuda.get_device_name(0), "| renderer", renderer,
      f"| {(time.time() - start) / 0.3:.2f} ms per frame")
PY
echo SETUP_OK
