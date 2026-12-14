#!/usr/bin/env bash
# Self-check of the patched official evaluator on our val GT (run scripts/setup_eval.sh first).
#
#   quick (default): val GT cut to frames < 300 (GT and "prediction" cut alike)
#       pass       GT vs GT                       -> HOTA >= 99.9, PalletTruck scored
#       fail_shift boxes moved 5 m along x        -> HOTA < 5
#       fail_noPT  PalletTruck predictions removed -> "Skipping class folder 'PalletTruck'"
#   FULL=1 also: the same three on the whole val GT, and Warehouse_022 (9,270 frames) scored
#       with --num_frames_to_eval 9000 (must stay < 99.9) and 9270 (must reach 99.9).
#
# Only ground_truth.json is downloaded (fetch_data.py --gt-only); no video, no GPU.
# Usage: bash scripts/eval_selfcheck.sh       (env: VAL_SCENES="11 13 20", FULL=0, QUICK_FRAMES=300,
#                                              DATA_ROOT, EVAL_ROOT, CHECK_DIR, DATA_CACHE)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-/content/data}"
EVAL_DIR="${EVAL_ROOT:-/content/mtmc_eval}/MTMC_Tracking_2025/eval"
CHECK_DIR="${CHECK_DIR:-/content/eval_check}"
VAL_SCENES="${VAL_SCENES:-11 13 20}"
QUICK_FRAMES="${QUICK_FRAMES:-300}"
FULL="${FULL:-0}"

[ -f "$EVAL_DIR/main.py" ] || { echo "ERROR: $EVAL_DIR/main.py missing -- run scripts/setup_eval.sh first" >&2; exit 1; }
mkdir -p "$CHECK_DIR"

gt_pairs () {   # "11 13" -> "11:<path> 13:<path>"
  local out=() sid f
  for sid in "$@"; do
    f="$(ls "$DATA_ROOT"/MTMC_Tracking_2026/*/"$(printf 'Warehouse_%03d' "$sid")"/ground_truth.json)"
    out+=("$sid:$f")
  done
  echo "${out[@]}"
}

echo "==> GT only for scenes: $VAL_SCENES $([ "$FULL" = 1 ] && echo 22)"
# shellcheck disable=SC2086
python "$HERE/fetch_data.py" --scenes $VAL_SCENES $([ "$FULL" = 1 ] && echo 22) --root "$DATA_ROOT" --gt-only

echo; echo "==> val GT -> 11-column txt"
# shellcheck disable=SC2046
python "$HERE/make_gt.py" "$CHECK_DIR/gt_val.txt" "$CHECK_DIR/scene_map_val.json" $(gt_pairs $VAL_SCENES)

RC=0
echo; echo "==> quick self-check (frames < $QUICK_FRAMES)"
python "$HERE/eval_utils.py" selfcheck --eval-dir "$EVAL_DIR" --gt "$CHECK_DIR/gt_val.txt" \
  --map "$CHECK_DIR/scene_map_val.json" --work "$CHECK_DIR/quick" --frames "$QUICK_FRAMES" || RC=1

if [ "$FULL" = 1 ]; then
  echo; echo "==> full val self-check (all frames)"
  python "$HERE/eval_utils.py" selfcheck --eval-dir "$EVAL_DIR" --gt "$CHECK_DIR/gt_val.txt" \
    --map "$CHECK_DIR/scene_map_val.json" --work "$CHECK_DIR/full" || RC=1
  echo; echo "==> Warehouse_022: --num_frames_to_eval 9000 vs 9270"
  # shellcheck disable=SC2046
  python "$HERE/make_gt.py" "$CHECK_DIR/gt_022.txt" "$CHECK_DIR/scene_map_022.json" $(gt_pairs 22)
  python "$HERE/eval_utils.py" frames-check --eval-dir "$EVAL_DIR" --gt "$CHECK_DIR/gt_022.txt" \
    --map "$CHECK_DIR/scene_map_022.json" --work "$CHECK_DIR/frames022" || RC=1
fi

echo
if [ "$RC" = 0 ]; then echo "SELF-CHECK PASS (logs: $CHECK_DIR)"; else echo "SELF-CHECK FAIL (logs: $CHECK_DIR)"; fi
exit "$RC"
