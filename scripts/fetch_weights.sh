#!/usr/bin/env bash
# Download the frozen Sparse4D RN50 checkpoint (NGC nvidia/tao/sparse4d_rn50, version
# trainable_v2.2) and check every file's exact byte size.
#
# NOTE: deployable_v2.2 ships only an .onnx file and does NOT work with GaugeAlign.
# Weights are under the NVIDIA Open Model License: never commit them to git.
#
# Usage: bash scripts/fetch_weights.sh [target_dir]      (default: $NGC_MODEL_DIR or /content/sparse4d_rn50_v2.2)
set -euo pipefail

DIR="${1:-${NGC_MODEL_DIR:-/content/sparse4d_rn50_v2.2}}"
BASE="https://api.ngc.nvidia.com/v2/models/org/nvidia/team/tao/sparse4d_rn50/trainable_v2.2/files?redirect=true&path="

declare -A SIZE=(
  [sparse4d_warehouse_v2.2_r50.pth]=574813977
  [_ov_kmeans900_v2.2_r50.npy]=79328
  [experiment.yaml]=7884
)

mkdir -p "$DIR"
for f in "${!SIZE[@]}"; do
  want="${SIZE[$f]}"
  if [ -f "$DIR/$f" ] && [ "$(stat -c %s "$DIR/$f")" = "$want" ]; then
    echo "ok (cached)  $f"
    continue
  fi
  echo "download     $f"
  wget -q --show-progress -O "$DIR/$f.part" "${BASE}${f}"
  got="$(stat -c %s "$DIR/$f.part")"
  if [ "$got" != "$want" ]; then
    echo "ERROR: $f is $got bytes, expected $want" >&2
    exit 1
  fi
  mv "$DIR/$f.part" "$DIR/$f"
  echo "ok           $f ($got bytes)"
done
echo "NGC_MODEL_DIR=$DIR"
