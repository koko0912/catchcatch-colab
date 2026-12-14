#!/usr/bin/env bash
# Official MTMC 2025 offline evaluator for local val scoring (the 2026 release ships none).
# CPU runtime is enough; no GPU needed.
#
#   1. evaluator code from Hugging Face (gated dataset: needs HF_TOKEN) -> $EVAL_DIR
#      (sample_data/*.txt, 48 MB of 2025 examples, are skipped)
#   2. utils/classes.py: 6 "Crate" -> "PalletTruck" and 'PalletTruck' added to CLASS_LIST.
#      Without CLASS_LIST the per-class loop never scores PalletTruck (scripts/eval_utils.py).
#   3. tabulate + pytorch3d at the evaluator's own pin (environment.yml: pytorch3d@75ebeea),
#      built from source once with -std=c++20 instead of the commit's -std=c++17 (newer torch
#      headers refuse C++17; no pytorch3d source is changed); the wheel is kept in
#      $WHEEL_CACHE (Drive) for later sessions.
#      Colab's torch is pinned so it is never replaced.
#   4. checks: patched classes import, box3d_overlap IoU on known boxes (1 and 1/3)
#
# Usage: bash scripts/setup_eval.sh   (env: EVAL_ROOT=/content/mtmc_eval, WHEEL_CACHE="" = off)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_ROOT="${EVAL_ROOT:-/content/mtmc_eval}"
EVAL_DIR="$EVAL_ROOT/MTMC_Tracking_2025/eval"
WHEEL_CACHE="${WHEEL_CACHE:-}"
P3D_REPO="https://github.com/facebookresearch/pytorch3d.git"
P3D_COMMIT="75ebeea"
P3D_TAG="75ebeea-cxx20"   # wheel cache folder: commit + build-flag change

step () { echo; echo "==> $*"; }

# ---- 1. evaluator code -----------------------------------------------------------
step "evaluator code -> $EVAL_DIR"
python - "$EVAL_ROOT" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download("nvidia/PhysicalAI-SmartSpaces", repo_type="dataset", local_dir=sys.argv[1],
                  allow_patterns=["MTMC_Tracking_2025/eval/*"],
                  ignore_patterns=["MTMC_Tracking_2025/eval/sample_data/*.txt"])
EOF
for f in main.py utils/__init__.py utils/classes.py utils/io_utils.py utils/trackeval/__init__.py \
         utils/trackeval/eval.py utils/trackeval/trackeval_utils.py utils/trackeval/metrics/hota.py \
         utils/trackeval/datasets/mtmc_challenge_3d_bbox.py; do
  [ -f "$EVAL_DIR/$f" ] || { echo "ERROR: missing $EVAL_DIR/$f" >&2; exit 1; }
done

# ---- 2. classes.py ---------------------------------------------------------------------
step "classes.py: PalletTruck = 6, in CLASS_LIST"
python "$HERE/eval_utils.py" patch-classes "$EVAL_DIR/utils/classes.py"
(cd "$EVAL_DIR" && python -c "
from utils.classes import CLASS_LIST as L, map_class_id_to_class_name as m
assert m[6] == 'PalletTruck' and 'PalletTruck' in L, (m, L)
print('classes OK:', {k: m[k] for k in range(7)})")

# ---- 3. packages -------------------------------------------------------------------------
step "tabulate, iopath, pytorch3d@$P3D_COMMIT (Colab torch pinned)"
CONSTRAINTS="$(mktemp)"
python -c "import torch; print(f'torch=={torch.__version__}')" > "$CONSTRAINTS"
pip install -q -c "$CONSTRAINTS" tabulate==0.9.0 iopath==0.1.10

if python -c "from pytorch3d.ops import box3d_overlap" 2>/dev/null; then
  echo "pytorch3d already importable: $(python -c 'import pytorch3d; print(pytorch3d.__version__)')"
else
  KEY="$(python -c 'import sys, torch; v = sys.version_info; print(f"cp{v.major}{v.minor}-torch{torch.__version__.replace("+", "_")}-{"cuda" if torch.cuda.is_available() else "cpu"}")')"
  WHL=""
  if [ -n "$WHEEL_CACHE" ] && ls "$WHEEL_CACHE/pytorch3d-$P3D_TAG/$KEY"/*.whl >/dev/null 2>&1; then
    WHL="$(ls "$WHEEL_CACHE/pytorch3d-$P3D_TAG/$KEY"/*.whl | head -1)"
    echo "using cached wheel: $WHL"
  else
    echo "building pytorch3d@$P3D_COMMIT (C++20) for $KEY (first time only; can take a long while)"
    BUILD="$(mktemp -d)"
    git clone -q --filter=blob:none "$P3D_REPO" "$BUILD/src"
    git -C "$BUILD/src" checkout -q "$P3D_COMMIT"
    # torch >= 2.10 headers need C++20; this commit's setup.py forces -std=c++17 (flag only)
    python "$HERE/eval_utils.py" patch-p3d-std "$BUILD/src/setup.py"
    T0=$(date +%s)
    if ! MAX_JOBS="$(nproc)" pip wheel -v --no-deps --no-build-isolation -w "$BUILD" "$BUILD/src" \
         > "$BUILD/build.log" 2>&1; then
      echo "---- first compiler errors ----" >&2
      grep -n -m20 -E "error:|fatal error|Killed" "$BUILD/build.log" >&2 || true
      echo "---- end of log ----" >&2
      tail -15 "$BUILD/build.log" >&2
      echo "ERROR: pytorch3d build failed (full log: $BUILD/build.log)" >&2
      exit 1
    fi
    echo "built in $(( $(date +%s) - T0 )) s"
    WHL="$(ls "$BUILD"/pytorch3d-*.whl | head -1)"
    if [ -n "$WHEEL_CACHE" ]; then
      mkdir -p "$WHEEL_CACHE/pytorch3d-$P3D_TAG/$KEY" && cp "$WHL" "$WHEEL_CACHE/pytorch3d-$P3D_TAG/$KEY/" \
        && echo "wheel saved to $WHEEL_CACHE/pytorch3d-$P3D_TAG/$KEY/" \
        || echo "WARNING: could not save the wheel to $WHEEL_CACHE; next session builds again"
    fi
  fi
  pip install -q -c "$CONSTRAINTS" "$WHL"
fi

# ---- 4. checks -----------------------------------------------------------------------------
step "3D IoU check"
python "$HERE/eval_utils.py" iou-check
echo
echo "evaluator ready: $EVAL_DIR"
