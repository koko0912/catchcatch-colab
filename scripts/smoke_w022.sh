#!/usr/bin/env bash
# Smoke test: is our Colab environment numerically the paper's?
#
# Re-runs exactly one cell of GaugeAlign's gauge stress test (scripts/gauge_stress.sh, d = 0):
#   Warehouse_022, frames 0..899 stride 6 (150 frames), 4 cameras, canonical shift
#   (-62.7303, -83.0016), score_thr 0.2, dec_thr 0.0, BGR, remap, default lambda (0.8)
# and scores it the same way as their scripts/gauge_score.py
# (evaluate_hota.py, block 'cls_comb_det_av').
#
# Paper value (README table, Warehouse_022 at offset 0 m): DetA 42.16.
# Acceptance band |DetA - 42.16| <= 2.0 is OUR choice (torch/CUDA differ from the paper's
# torch 2.0.1/cu118; their own docs say decode differences move scores by < 0.1).
#
# Env: DATA_ROOT, NGC_MODEL_DIR, GA_DIR, OUT_DIR (same defaults as run_scene.sh)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-/content/data}"
NGC_MODEL_DIR="${NGC_MODEL_DIR:-/content/sparse4d_rn50_v2.2}"
GA_DIR="${GA_DIR:-/content/GaugeAlign}"
OUT_DIR="${OUT_DIR:-/content/out}"
W="$OUT_DIR/smoke_w022"; mkdir -p "$W"
SCENE_DIR="$DATA_ROOT/MTMC_Tracking_2026/val/Warehouse_022"
PAPER_DETA=42.16; BAND=2.0

[ -f "$SCENE_DIR/ground_truth.json" ] || { echo "ERROR: run: python scripts/fetch_data.py --scenes 22 --root $DATA_ROOT" >&2; exit 1; }

T0=$(date +%s)
echo "[$(date +%T)] decode 150 frames x 4 cameras + canonicalize"
python "$GA_DIR/gaugealign/build_pkl.py" \
  --scene_dir "$SCENE_DIR" --scene_name Warehouse_022 --scene_id 22 \
  --start 0 --end 900 --stride 6 \
  --frames_dir "$W/frames" --out_pkl "$W/w022.pkl" --half_res \
  --shift_x -62.7303 --shift_y -83.0016 --out_gt "$W/gt_22.txt" \
  > "$W/build.log" 2>&1 || { tail -20 "$W/build.log" >&2; exit 1; }
grep -m1 "re-center shift" "$W/build.log"
T1=$(date +%s)

echo "[$(date +%T)] inference"
python "$GA_DIR/gaugealign/run_infer.py" \
  --config "$NGC_MODEL_DIR/experiment.yaml" --ckpt "$NGC_MODEL_DIR/sparse4d_warehouse_v2.2_r50.pth" \
  --anchor "$NGC_MODEL_DIR/_ov_kmeans900_v2.2_r50.npy" \
  --pkl "$W/w022.pkl" --out "$W/pred_22.txt" --scene_id 22 \
  --score_thr 0.2 --dec_thr 0.0 --to_rgb 0 --remap --half_res --num_workers 2 \
  > "$W/infer.log" 2>&1 || { tail -30 "$W/infer.log" >&2; exit 1; }
T2=$(date +%s)
grep -E "fps|wrote" "$W/infer.log" | tail -2

echo "[$(date +%T)] 3D-HOTA (local TrackEval)"
(cd "$GA_DIR" && python scripts/evaluate_hota.py --gt "$W/gt_22.txt" --pred "$W/pred_22.txt" --cores 2) \
  > "$W/hota.log" 2>&1 || { tail -30 "$W/hota.log" >&2; exit 1; }
RES="$(python "$HERE/pipeline_utils.py" deta "$W/hota.log")"
rm -rf "$W/frames" "$W/w022.pkl"

echo
echo "result : $RES"
echo "paper  : DetA $PAPER_DETA"
echo "time   : decode $((T1-T0)) s, inference $((T2-T1)) s for 150 frames x 4 cameras"
python - "$RES" "$PAPER_DETA" "$BAND" <<'EOF'
import sys
deta = float(dict(kv.split("=") for kv in sys.argv[1].split())["DetA"])
paper, band = float(sys.argv[2]), float(sys.argv[3])
if deta < 1.0:
    sys.exit("FAIL: DetA ~ 0 -> canonicalization is not active (check the 're-center shift' line)")
if abs(deta - paper) > band:
    sys.exit(f"FAIL: DetA {deta:.2f} is {deta - paper:+.2f} from the paper; investigate before full runs")
print(f"PASS: DetA {deta:.2f} ({deta - paper:+.2f} vs paper)")
EOF
