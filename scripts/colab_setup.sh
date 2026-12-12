#!/usr/bin/env bash
# One-time-per-session environment for GaugeAlign on a Colab GPU runtime.
#
#   1. checks the GPU and that nvcc's CUDA major version matches torch's
#   2. fetches GaugeAlign at a pinned commit (their code is not copied into this repo)
#   3. NVIDIA TAO backend @ Release/7.0.1 + the GaugeAlign patch (their setup script)
#   4. TrackEval fork for local 3D-HOTA (their setup script)
#   5. pip packages, with Colab's own torch pinned so it is never replaced
#   6. builds the deformable-aggregation CUDA extension and verifies the imports
#
#      (shapely is needed by the TrackEval fork's AICity adapter for local scoring)
#
# Differences from GaugeAlign docs/INSTALL.md (on purpose, for Colab):
#   - one environment on Colab's torch/CUDA instead of two conda envs (torch 2.0.1/cu118)
#   - adds fvcore, pyquaternion, pytorch_lightning: imported at module level by the TAO
#     Sparse4D inference path but missing from GaugeAlign's requirements-infer.txt
#   - TAO's ONNX-export monkeypatch in nvidia_tao_pytorch/cv/__init__.py is disabled
#     (needs private torch.onnx modules missing from newer torch; not used for inference)
#   - numpy / opencv / scipy / h5py are left as Colab ships them (not downgraded)
#
# Usage: bash scripts/colab_setup.sh          (env: GA_DIR, default /content/GaugeAlign)
set -euo pipefail

GA_DIR="${GA_DIR:-/content/GaugeAlign}"
GA_REPO="https://github.com/HyperbolicCurve/GaugeAlign-AICity2026.git"
GA_COMMIT="fd960d61e79d8984b03573f10b588a3c512c9cc6"
export PATH="/usr/local/cuda/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

step () { echo; echo "==> $*"; }

# ---- 1. GPU + toolchain -------------------------------------------------------
step "GPU and CUDA toolchain"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python - <<'EOF'
import sys, torch
print(f"python {sys.version.split()[0]} | torch {torch.__version__} | torch CUDA {torch.version.cuda}")
if not torch.cuda.is_available():
    sys.exit("ERROR: no GPU. Runtime > Change runtime type > select a GPU.")
print("gpu:", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
EOF
NVCC_VER="$(nvcc --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p')"
TORCH_CUDA="$(python -c 'import torch; print(torch.version.cuda)')"
echo "nvcc $NVCC_VER | torch built with CUDA $TORCH_CUDA"
if [ "${NVCC_VER%%.*}" != "${TORCH_CUDA%%.*}" ]; then
  echo "ERROR: nvcc major ($NVCC_VER) != torch CUDA major ($TORCH_CUDA); the extension will not build." >&2
  exit 1
fi

# ---- 2. GaugeAlign at a pinned commit ----------------------------------------
step "GaugeAlign @ ${GA_COMMIT:0:7}"
if [ ! -d "$GA_DIR/.git" ]; then
  git init -q "$GA_DIR"
  git -C "$GA_DIR" remote add origin "$GA_REPO"
  git -C "$GA_DIR" fetch -q --depth 1 origin "$GA_COMMIT"
  git -C "$GA_DIR" checkout -q FETCH_HEAD
fi
HEAD_NOW="$(git -C "$GA_DIR" rev-parse HEAD)"
[ "$HEAD_NOW" = "$GA_COMMIT" ] || { echo "ERROR: $GA_DIR is at $HEAD_NOW, expected $GA_COMMIT" >&2; exit 1; }

# ---- 3-4. TAO backend + patch, TrackEval --------------------------------------
step "NVIDIA TAO backend (Release/7.0.1) + GaugeAlign patch"
bash "$GA_DIR/scripts/setup_tao_backend.sh"
# TAO's cv/__init__.py monkeypatches ONNX export with private torch.onnx modules that newer
# torch no longer has (ImportError: _exporter_states). Inference never exports, so skip it.
echo "TAO ONNX-export monkeypatch: $(python "$(dirname "${BASH_SOURCE[0]}")/pipeline_utils.py" skip-onnx-patch \
  "$GA_DIR/third_party/tao_pytorch_backend/nvidia_tao_pytorch/cv/__init__.py")"
step "TrackEval (local 3D-HOTA)"
bash "$GA_DIR/scripts/setup_trackeval.sh"

# ---- 5. pip ---------------------------------------------------------------------
step "pip packages (Colab torch pinned)"
CONSTRAINTS="$(mktemp)"
python - > "$CONSTRAINTS" <<'EOF'
import torch, torchvision
print(f"torch=={torch.__version__}")
print(f"torchvision=={torchvision.__version__}")
EOF
pip install -q -c "$CONSTRAINTS" \
  omegaconf==2.3.1 einops==0.8.2 timm==1.0.27 \
  fvcore==0.1.5.post20221221 pyquaternion==0.9.9 pytorch_lightning==2.6.6 \
  shapely \
  "huggingface_hub>=0.30"
rm -f "$CONSTRAINTS"

# ---- 6. CUDA extension + import check ---------------------------------------------
step "build deformable-aggregation CUDA extension"
OPS="$GA_DIR/third_party/tao_pytorch_backend/nvidia_tao_pytorch/cv/sparse4d/model/ops"
if ! ls "$OPS"/deformable_aggregation_ext*.so >/dev/null 2>&1; then
  export TORCH_CUDA_ARCH_LIST="$(python -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability(0))')"
  echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
  (cd "$OPS" && python setup_ext.py build_ext --inplace > "$GA_DIR/build_ext.log" 2>&1) || {
    tail -40 "$GA_DIR/build_ext.log" >&2; echo "ERROR: extension build failed (full log: $GA_DIR/build_ext.log)" >&2; exit 1; }
fi

step "import check"
python - "$GA_DIR" <<'EOF'
import sys
ga = sys.argv[1]
sys.path.insert(0, f"{ga}/third_party/tao_pytorch_backend")
sys.path.insert(0, f"{ga}/third_party")   # spatialai_data_utils stub shipped by GaugeAlign
from nvidia_tao_pytorch.cv.sparse4d.model.ops import deformable_aggregation_ext  # noqa: F401
from nvidia_tao_pytorch.cv.sparse4d.model.sparse4d import Sparse4D  # noqa: F401
from nvidia_tao_pytorch.cv.sparse4d.dataloader.dataset import Omniverse3DDetTrackDataset  # noqa: F401
sys.path.insert(0, f"{ga}/third_party/TrackEval")
import trackeval  # noqa: E402,F401  (fails early if the scorer cannot import)
import numpy, cv2
print("imports ok | numpy", numpy.__version__, "| opencv", cv2.__version__)
EOF
echo
echo "setup complete: GA_DIR=$GA_DIR"
