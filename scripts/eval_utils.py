#!/usr/bin/env python3
"""Helpers for the official MTMC 2025 offline evaluator (used for 2026 val scoring).

    python scripts/eval_utils.py patch-classes <eval_dir>/utils/classes.py
    python scripts/eval_utils.py patch-p3d-std <pytorch3d>/setup.py
    python scripts/eval_utils.py iou-check
    python scripts/eval_utils.py selfcheck --eval-dir D --gt gt_val.txt --map scene_map_val.json --work W [--frames 300]
    python scripts/eval_utils.py frames-check --eval-dir D --gt gt_022.txt --map scene_map_022.json --work W

selfcheck runs the evaluator three times and checks each against what it must do:
  pass       GT scored against itself         -> Final HOTA >= 99.9 and PalletTruck scored (if in GT)
  fail_shift every box moved 5 m along x      -> Final HOTA < 5 (near 0; a shifted box can still
             touch a neighbouring object of the same class at the lowest IoU thresholds)
  fail_noPT  PalletTruck predictions removed  -> "Skipping class folder 'PalletTruck'" in the log
             (the evaluator drops a class with no predictions instead of scoring it 0)
frames-check scores a 9,270-frame scene (022) with --num_frames_to_eval 9000 and 9270:
  9000 must stay below 99.9 (GT of the last 270 frames counts as missed), 9270 must reach 99.9.
Exit code 1 if any check fails. Logs: <work>/<name>.log
"""
import argparse
import os
import re
import subprocess
import sys

PALLET_TRUCK = 6
PASS_HOTA = 99.9
SHIFT_MAX_HOTA = 5.0


# ---- log parsing ---------------------------------------------------------------
def parse_final(log: str) -> dict:
    """{'HOTA': .., 'DetA': .., 'AssA': .., 'LocA': ..} from the evaluator's last lines."""
    out = {}
    for k in ("HOTA", "DetA", "AssA", "LocA"):
        m = re.findall(rf"Final {k}: ([-0-9.eE+naninf]+)", log)
        if m:
            out[k] = float(m[-1])
    if "HOTA" not in out:
        raise ValueError("no 'Final HOTA' line in the evaluator log (it probably crashed)")
    return out


def class_scored(log: str, name: str) -> bool:
    return f"Evaluating all BEV sensors on class {name}." in log


def class_skipped(log: str, name: str) -> bool:
    return f"Skipping class folder '{name}'" in log


# ---- 11-column row transforms (scene class obj frame x y z w l h yaw) -----------
def cut_frames(rows, n_frames: int):
    return [r for r in rows if int(r.split(" ")[3]) < n_frames]


def shift_x(rows, dx: float):
    out = []
    for r in rows:
        f = r.split(" ")
        f[4] = f"{float(f[4]) + dx:.4f}"
        out.append(" ".join(f))
    return out


def drop_class(rows, cid: int):
    return [r for r in rows if int(r.split(" ")[1]) != cid]


def keep_scenes(rows, scenes):
    return [r for r in rows if int(r.split(" ")[0]) in scenes]


# ---- classes.py patch ------------------------------------------------------------
def patch_classes(src: str) -> str:
    """6: "Crate" -> 6: "PalletTruck", and add 'PalletTruck' to CLASS_LIST (per-class loop
    iterates CLASS_LIST only). Idempotent; raises if the file is not the expected one."""
    if '6: "PalletTruck"' not in src:
        if '6: "Crate"' not in src:
            raise ValueError('classes.py: neither 6: "Crate" nor 6: "PalletTruck" found')
        src = src.replace('6: "Crate"', '6: "PalletTruck"', 1)
    m = re.search(r"CLASS_LIST\s*=\s*\[(.*?)\]", src, re.S)
    if not m:
        raise ValueError("classes.py: CLASS_LIST not found")
    if "'PalletTruck'" not in m.group(1) and '"PalletTruck"' not in m.group(1):
        m2 = re.search(r"^([ \t]*)'AgilityDigit',[ \t]*$", m.group(1), re.M)
        if not m2:
            raise ValueError("classes.py: 'AgilityDigit' not found in CLASS_LIST")
        at = m.start(1) + m2.end()
        src = src[:at] + f"\n{m2.group(1)}'PalletTruck'," + src[at:]
    return src


def patch_p3d_std(src: str) -> str:
    """pytorch3d@75ebeea setup.py forces -std=c++17, but torch >= 2.10 headers need C++20
    ("#error C++20 or later compatible compiler is required"). Only the flag changes;
    no pytorch3d source (e.g. csrc/iou_box3d) is touched. Idempotent."""
    if '"-std=c++17"' not in src and '"-std=c++20"' not in src:
        raise ValueError("setup.py: no -std=c++17 / -std=c++20 flag found")
    return src.replace('"-std=c++17"', '"-std=c++20"')

# ---- evaluator runs ---------------------------------------------------------------
def read_rows(path):
    with open(path) as f:
        return [l.rstrip("\n") for l in f if l.strip()]


def write_rows(path, rows):
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")


def run_eval(eval_dir, gt, pred, scene_map, out_dir, log_path, cores, n_frames):
    cmd = [sys.executable, "main.py", "--ground_truth_file", gt, "--input_file", pred,
           "--scene_id_2_scene_name_file", scene_map, "--num_cores", str(cores),
           "--output_dir", out_dir, "--num_frames_to_eval", str(n_frames)]
    r = subprocess.run(cmd, cwd=eval_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(log_path, "w") as f:
        f.write(r.stdout)
    return r.returncode, r.stdout


def judge(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name:<11} {detail}", flush=True)
    return ok


def scores_or_none(log):
    try:
        return parse_final(log)
    except ValueError:
        return None


def selfcheck(a):
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    gt = read_rows(a.gt)
    if a.frames:
        gt = cut_frames(gt, a.frames)
    has_pt = any(int(r.split(" ")[1]) == PALLET_TRUCK for r in gt)
    files = {"gt": gt, "fail_shift": shift_x(gt, 5.0), "fail_noPT": drop_class(gt, PALLET_TRUCK)}
    paths = {}
    for k, rows in files.items():
        paths[k] = os.path.join(work, f"{k}.txt")
        write_rows(paths[k], rows)
    n_frames = a.frames or a.num_frames
    print(f"GT rows {len(gt)} | frames < {n_frames} | PalletTruck in GT: {has_pt}", flush=True)

    ok = True
    smap = os.path.abspath(a.map)
    for name, pred in (("pass", paths["gt"]), ("fail_shift", paths["fail_shift"]),
                       ("fail_noPT", paths["fail_noPT"])):
        if name == "fail_noPT" and not has_pt:
            print(f"SKIP  {name:<11} no PalletTruck in this GT", flush=True)
            continue
        print(f"... {name}", flush=True)
        rc, log = run_eval(a.eval_dir, paths["gt"], pred, smap, os.path.join(work, f"out_{name}"),
                           os.path.join(work, f"{name}.log"), a.cores, n_frames)
        s = scores_or_none(log)
        if rc != 0 or s is None:
            ok &= judge(name, False, f"evaluator failed (exit {rc}); see {work}/{name}.log")
            continue
        if name == "pass":
            pt_ok = class_scored(log, "PalletTruck") or not has_pt
            ok &= judge(name, s["HOTA"] >= PASS_HOTA and pt_ok,
                        f"HOTA {s['HOTA']:.3f} (>= {PASS_HOTA}), PalletTruck scored: {class_scored(log, 'PalletTruck')}")
        elif name == "fail_shift":
            ok &= judge(name, s["HOTA"] < SHIFT_MAX_HOTA, f"HOTA {s['HOTA']:.3f} (< {SHIFT_MAX_HOTA})")
        else:
            ok &= judge(name, class_skipped(log, "PalletTruck"),
                        f"PalletTruck skipped: {class_skipped(log, 'PalletTruck')}, HOTA {s['HOTA']:.3f}"
                        " (not lowered: missing classes are dropped, not scored 0)")
    return ok


def frames_check(a):
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    gt = os.path.abspath(a.gt)
    ok = True
    res = {}
    for n in (9000, 9270):
        print(f"... frames {n}", flush=True)
        rc, log = run_eval(a.eval_dir, gt, gt, os.path.abspath(a.map), os.path.join(work, f"out_f{n}"),
                           os.path.join(work, f"frames_{n}.log"), a.cores, n)
        s = scores_or_none(log)
        if rc != 0 or s is None:
            ok &= judge(f"frames_{n}", False, f"evaluator failed (exit {rc}); see {work}/frames_{n}.log")
            continue
        res[n] = s["HOTA"]
    if 9000 in res:
        ok &= judge("frames_9000", res[9000] < PASS_HOTA, f"HOTA {res[9000]:.3f} (< {PASS_HOTA}: last 270 frames missed)")
    if 9270 in res:
        ok &= judge("frames_9270", res[9270] >= PASS_HOTA, f"HOTA {res[9270]:.3f} (>= {PASS_HOTA})")
    return ok


def iou_check():
    """pytorch3d box3d_overlap on known boxes: same box -> 1, half-shifted -> 1/3."""
    import torch
    from pytorch3d.ops import box3d_overlap
    unit = torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                         [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=torch.float32)
    shifted = unit + torch.tensor([0.5, 0.0, 0.0])
    _, iou = box3d_overlap(unit[None], torch.stack([unit, shifted]))
    got = iou[0].tolist()
    print(f"box3d_overlap IoU: same {got[0]:.4f} (expect 1), half-shifted {got[1]:.4f} (expect 0.3333)")
    return abs(got[0] - 1) < 1e-4 and abs(got[1] - 1 / 3) < 1e-4


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("patch-classes")
    p.add_argument("path")
    p = sub.add_parser("patch-p3d-std")
    p.add_argument("path")
    sub.add_parser("iou-check")
    for name in ("selfcheck", "frames-check"):
        p = sub.add_parser(name)
        p.add_argument("--eval-dir", required=True)
        p.add_argument("--gt", required=True)
        p.add_argument("--map", required=True)
        p.add_argument("--work", required=True)
        p.add_argument("--cores", type=int, default=os.cpu_count() or 2)
        if name == "selfcheck":
            p.add_argument("--frames", type=int, default=0, help="cut GT to frames < N (quick check)")
            p.add_argument("--num-frames", type=int, default=9000)
    a = ap.parse_args()

    if a.cmd in ("patch-classes", "patch-p3d-std"):
        with open(a.path) as f:
            src = f.read()
        new = patch_classes(src) if a.cmd == "patch-classes" else patch_p3d_std(src)
        with open(a.path, "w") as f:
            f.write(new)
        print("patched" if new != src else "already patched")
        return
    if a.cmd == "iou-check":
        ok = iou_check()
    elif a.cmd == "selfcheck":
        ok = selfcheck(a)
    else:
        ok = frames_check(a)
    print("ALL PASS" if ok else "SOME CHECKS FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
