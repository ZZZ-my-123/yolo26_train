#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-yolo26_train}"
PY_VER="${PY_VER:-3.10}"
TORCH_VER="${TORCH_VER:-2.10.0}"
TV_VER="${TV_VER:-0.25.0}"
TA_VER="${TA_VER:-2.10.0}"
CUDA_WHL="${CUDA_WHL:-cu128}"   # 5090 推荐至少 cu128；也可以改成 cu130

echo "[setup] env=${ENV_NAME} python=${PY_VER} torch=${TORCH_VER} ${CUDA_WHL}"

if ! command -v conda >/dev/null 2>&1; then
  echo "[setup][error] conda not found"
  exit 1
fi

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "[setup] conda env ${ENV_NAME} already exists"
else
  conda create -y -n "${ENV_NAME}" python="${PY_VER}" pip
fi

conda activate "${ENV_NAME}"

python -m pip install --upgrade pip setuptools wheel

# 先装 PyTorch。5090 不建议再用 cu118/cu121 这种旧轮子。
python -m pip install \
  "torch==${TORCH_VER}" \
  "torchvision==${TV_VER}" \
  "torchaudio==${TA_VER}" \
  --index-url "https://download.pytorch.org/whl/${CUDA_WHL}"

# 项目里 transforms3d 老版本会踩 np.float，所以这里直接把 numpy 固定到兼容范围。
python -m pip install \
  "numpy==1.23.5" \
  "scipy<1.14" \
  "opencv-python" \
  "pillow" \
  "matplotlib" \
  "pyyaml" \
  "tqdm" \
  "mujoco>=3.2.3,<3.4" \
  "spatialmath-python" \
  "transforms3d" \
  "open3d" \
  "ultralytics==8.4.37"

# 环境内固定几个常用变量，避免 ~/.local 污染和 matplotlib 缓存权限问题
conda env config vars set \
  PYTHONNOUSERSITE=1 \
  MPLCONFIGDIR=/tmp/matplotlib-cache \
  MUJOCO_GL=egl

conda deactivate
conda activate "${ENV_NAME}"

echo "[setup] verifying..."
python - <<'PY'
import os
import torch
import ultralytics
from ultralytics import YOLO

print("python env OK")
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
print("ultralytics:", ultralytics.__version__)

# 这里只做一次轻量加载验证，不强制下载大模型
model = YOLO("yolo26n-seg.pt")
print("YOLO26 load OK")
print("PYTHONNOUSERSITE =", os.environ.get("PYTHONNOUSERSITE"))
print("MUJOCO_GL =", os.environ.get("MUJOCO_GL"))
PY

echo
echo "[setup] done"
echo "[setup] use it with:"
echo "  conda activate ${ENV_NAME}"
echo "  export CUDA_VISIBLE_DEVICES=3"
echo "  yolo checks"

