#!/usr/bin/env bash
# Run the GaugeAlign rank-1 recipe (frozen Sparse4D + gauge canonicalization) on ANY scene
# (train / val / test), one GPU, no conda, resumable chunk by chunk.
#
# Per chunk: build_pkl.py --auto_center --half_res  ->  run_infer.py (lambda=0.95, remap)
#            ->  floor_roi.py (margin 20 m)  ->  results saved to OUT_DIR, frames deleted.
# Finished chunks are skipped on re-run, so a Colab disconnect costs at most one chunk.
#
# Usage:  bash scripts/run_scene.sh <scene_id>          e.g.  bash scripts/run_scene.sh 22
# Env:
#   DATA_ROOT      dir that contains MTMC_Tracking_2026/        (default /content/data)
#   NGC_MODEL_DIR  Sparse4D trainable_v2.2 files                (default /content/sparse4d_rn50_v2.2)
#   GA_DIR         GaugeAlign checkout from colab_setup.sh      (default /content/GaugeAlign)
#   OUT_DIR        results (put it on Drive)                    (default /content/out)
#   WORK_DIR       scratch for decoded frames / pkl             (default /content/work)
#   CHUNK          frames per chunk, 0 = whole scene            (default 1800 = 1 min)
#   STRIDE         frame stride (1 = every frame, as in rank-1) (default 1)
#   CONF_DECAY     instance-bank lambda                         (default 0.95, rank-1 value)
#   NUM_WORKERS    dataloader workers                           (default 2, Colab vCPUs)
#
# Caveat: the tracker's instance bank restarts at each chunk boundary, so object ids are
# offset per chunk when merging (they never collide) but tracks are cut there. Use CHUNK=0
# to match the paper exactly when the session is long enough.
set -euo pipefail

SID="${1:?usage: run_scene.sh <scene_id>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-/content/data}"
NGC_MODEL_DIR="${NGC_MODEL_DIR:-/content/sparse4d_rn50_v2.2}"
GA_DIR="${GA_DIR:-/content/GaugeAlign}"
OUT_DIR="${OUT_DIR:-/content/out}"
WORK_DIR="${WORK_DIR:-/content/work}"
CHUNK="${CHUNK:-1800}"
STRIDE="${STRIDE:-1}"
CONF_DECAY="${CONF_DECAY:-0.95}"
NUM_WORKERS="${NUM_WORKERS:-2}"

# rank-1 hyper-parameters (GaugeAlign configs/gaugealign_cd95.yaml)
SCORE_THR=0.2; DEC_THR=0.0; TO_RGB=0; ROI_MARGIN=20.0; ROI_ZMIN=-0.5; ROI_ZMAX=3.2

SPLIT="$(python -c 'import sys; sys.path.insert(0, sys.argv[1]); import fetch_data; print(fetch_data.scene_split(int(sys.argv[2])))' "$HERE" "$SID")"
SCENE="$(printf 'Warehouse_%03d' "$SID")"
SCENE_DIR="$DATA_ROOT/MTMC_Tracking_2026/$SPLIT/$SCENE"
CKPT="$NGC_MODEL_DIR/sparse4d_warehouse_v2.2_r50.pth"
ANCHOR="$NGC_MODEL_DIR/_ov_kmeans900_v2.2_r50.npy"
EXPYAML="$NGC_MODEL_DIR/experiment.yaml"

for f in "$CKPT" "$ANCHOR" "$EXPYAML" "$SCENE_DIR/calibration.json"; do
  [ -f "$f" ] || { echo "ERROR: missing $f" >&2; exit 1; }
done
[ -d "$GA_DIR/third_party/tao_pytorch_backend" ] || { echo "ERROR: run scripts/colab_setup.sh first" >&2; exit 1; }
if [ "$CHUNK" != "0" ] && [ $(( CHUNK % STRIDE )) -ne 0 ]; then
  echo "ERROR: CHUNK ($CHUNK) must be a multiple of STRIDE ($STRIDE)" >&2; exit 1
fi

# every camera listed in calibration must have its video, and all must agree on frame count
NF="$(python - "$SCENE_DIR" <<'EOF'
import cv2, glob, json, os, sys
d = sys.argv[1]
cams = [s["id"] for s in json.load(open(f"{d}/calibration.json"))["sensors"] if s.get("type") == "camera"]
miss = [c for c in cams if not os.path.isfile(f"{d}/videos/{c}.mp4")]
if miss:
    sys.exit(f"ERROR: {len(miss)} videos missing, e.g. {miss[:3]} -- run fetch_data.py")
n = {int(cv2.VideoCapture(f"{d}/videos/{c}.mp4").get(cv2.CAP_PROP_FRAME_COUNT)) for c in cams}
if len(n) != 1:
    sys.exit(f"ERROR: cameras disagree on frame count: {sorted(n)}")
print(n.pop())
EOF
)"

S_OUT="$OUT_DIR/$SCENE"; mkdir -p "$S_OUT/chunks" "$S_OUT/logs" "$WORK_DIR"
HAS_GT=0; [ -f "$SCENE_DIR/ground_truth.json" ] && HAS_GT=1

# never mix chunks produced with different settings
SETTINGS="chunk=$CHUNK stride=$STRIDE conf_decay=$CONF_DECAY score_thr=$SCORE_THR"
if [ -f "$S_OUT/settings.txt" ] && [ "$(cat "$S_OUT/settings.txt")" != "$SETTINGS" ]; then
  echo "ERROR: $S_OUT was produced with: $(cat "$S_OUT/settings.txt")" >&2
  echo "       now requested:          $SETTINGS" >&2
  echo "       use another OUT_DIR, or delete that folder to start over." >&2
  exit 1
fi
echo "$SETTINGS" > "$S_OUT/settings.txt"
echo "=== $SCENE ($SPLIT) | $NF frames | chunk $CHUNK | stride $STRIDE | lambda $CONF_DECAY | GT $HAS_GT ==="

ROI_FILES=(); GT_FILES=()
while read -r S E; do
  TAG="$(printf '%05d_%05d' "$S" "$E")"
  RAW="$S_OUT/chunks/pred_raw_$TAG.txt"
  ROI="$S_OUT/chunks/pred_roi_$TAG.txt"
  GT="$S_OUT/chunks/gt_$TAG.txt"
  DONE="$S_OUT/chunks/.done_$TAG"
  ROI_FILES+=("$ROI"); [ "$HAS_GT" = 1 ] && GT_FILES+=("$GT")
  if [ -f "$DONE" ]; then echo "[$TAG] done earlier, skipping"; continue; fi

  FRAMES="$WORK_DIR/frames_$SCENE"; PKL="$WORK_DIR/${SCENE}_$TAG.pkl"
  GTARG=(); [ "$HAS_GT" = 1 ] && GTARG=(--out_gt "$GT")
  T0=$(date +%s)
  echo "[$(date +%T)] [$TAG] decode + canonicalize"
  python "$GA_DIR/gaugealign/build_pkl.py" \
    --scene_dir "$SCENE_DIR" --scene_name "$SCENE" --scene_id "$SID" \
    --start "$S" --end "$E" --stride "$STRIDE" \
    --frames_dir "$FRAMES" --out_pkl "$PKL" --auto_center --half_res "${GTARG[@]}" \
    > "$S_OUT/logs/build_$TAG.log" 2>&1 || { tail -20 "$S_OUT/logs/build_$TAG.log" >&2; exit 1; }
  grep -m1 "re-center shift" "$S_OUT/logs/build_$TAG.log"
  T1=$(date +%s)

  echo "[$(date +%T)] [$TAG] inference"
  python "$GA_DIR/gaugealign/run_infer.py" \
    --config "$EXPYAML" --ckpt "$CKPT" --anchor "$ANCHOR" \
    --pkl "$PKL" --out "$RAW" --scene_id "$SID" \
    --score_thr "$SCORE_THR" --dec_thr "$DEC_THR" --to_rgb "$TO_RGB" \
    --remap --half_res --num_workers "$NUM_WORKERS" --conf_decay "$CONF_DECAY" \
    > "$S_OUT/logs/infer_$TAG.log" 2>&1 || { tail -30 "$S_OUT/logs/infer_$TAG.log" >&2; exit 1; }
  T2=$(date +%s)

  python "$GA_DIR/gaugealign/floor_roi.py" \
    --calib "$SCENE_DIR/calibration.json" --pred "$RAW" --mode filter --out "$ROI" \
    --margin "$ROI_MARGIN" --zmin "$ROI_ZMIN" --zmax "$ROI_ZMAX" \
    > "$S_OUT/logs/roi_$TAG.log" 2>&1 || { tail -20 "$S_OUT/logs/roi_$TAG.log" >&2; exit 1; }

  rm -rf "$FRAMES" "$PKL"
  NFR=$(( (E - S + STRIDE - 1) / STRIDE ))
  python - "$TAG" "$NFR" "$((T1-T0))" "$((T2-T1))" "$RAW" "$ROI" <<'EOF' | tee -a "$S_OUT/timing.tsv"
import sys
tag, nfr, dec, inf, raw, roi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
cnt = lambda p: sum(1 for l in open(p) if l.strip())
print(f"{tag}\tframes={nfr}\tdecode_s={dec}\tinfer_s={inf}\tinfer_fps={nfr/max(inf,1):.2f}\traw={cnt(raw)}\troi={cnt(roi)}")
EOF
  touch "$DONE"
done < <(python "$HERE/pipeline_utils.py" chunks "$NF" "$CHUNK")

N=$(python "$HERE/pipeline_utils.py" merge "$S_OUT/pred_roi.txt" "${ROI_FILES[@]}")
echo "merged $N rows -> $S_OUT/pred_roi.txt"
if [ "$HAS_GT" = 1 ]; then cat "${GT_FILES[@]}" > "$S_OUT/gt.txt"; echo "GT -> $S_OUT/gt.txt"; fi
echo "=== $SCENE done ==="
