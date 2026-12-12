#!/usr/bin/env python3
"""Download only what inference needs from nvidia/PhysicalAI-SmartSpaces.

Per scene: videos/*.mp4 + calibration.json (+ ground_truth.json for train/val).
Depth (.h5, ~2.4 TB in total) and everything else are never selected.

    python scripts/fetch_data.py --scenes 22 26 --root /content/data           # download
    python scripts/fetch_data.py --scenes 4 5 11 15 16 22 --root . --dry-run   # list + sizes only

The dataset is gated: accept its terms on Hugging Face with your account and set
HF_TOKEN (in Colab: Secrets panel -> HF_TOKEN).
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ID = "nvidia/PhysicalAI-SmartSpaces"
SUBSET = "MTMC_Tracking_2026"


def scene_split(sid: int) -> str:
    """Scene number -> split folder (fixed by the 2026 release)."""
    if 0 <= sid <= 19:
        return "train"
    if 20 <= sid <= 22:
        return "val"
    if 23 <= sid <= 27:
        return "test"
    raise ValueError(f"unknown scene {sid}: MTMC_Tracking_2026 has scenes 0-27")


def scene_prefix(sid: int) -> str:
    return f"{SUBSET}/{scene_split(sid)}/Warehouse_{sid:03d}"


def select_files(paths, sid: int, with_gt: bool):
    """From a repo listing, keep the scene's videos, calibration and (optionally) GT."""
    pre = scene_prefix(sid) + "/"
    keep = []
    for p in paths:
        if not p.startswith(pre):
            continue
        rel = p[len(pre):]
        if rel == "calibration.json" or (with_gt and rel == "ground_truth.json"):
            keep.append(p)
        elif rel.startswith("videos/") and rel.endswith(".mp4") and rel.count("/") == 1:
            keep.append(p)
    if not any(p.endswith("/calibration.json") for p in keep):
        raise RuntimeError(f"Warehouse_{sid:03d}: calibration.json not found in the listing")
    if not any(p.endswith(".mp4") for p in keep):
        raise RuntimeError(f"Warehouse_{sid:03d}: no videos found in the listing")
    return keep


def list_scene(api, sid: int):
    """Return {path: size} for every file under the scene (listing only, no download)."""
    out = {}
    for f in api.list_repo_tree(REPO_ID, repo_type="dataset",
                                path_in_repo=scene_prefix(sid), recursive=True):
        size = getattr(f, "size", None)
        if size is not None:  # files only
            out[f.path] = size
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", type=int, nargs="+", required=True, help="scene numbers, e.g. 4 5 22")
    ap.add_argument("--root", required=True, help="download root; files land in <root>/MTMC_Tracking_2026/...")
    ap.add_argument("--no-gt", action="store_true", help="skip ground_truth.json")
    ap.add_argument("--dry-run", action="store_true", help="only list files and sizes")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    plan = []
    for sid in args.scenes:
        listing = list_scene(api, sid)
        sel = select_files(listing.keys(), sid, with_gt=not args.no_gt and scene_split(sid) != "test")
        size = sum(listing[p] for p in sel)
        n_mp4 = sum(p.endswith(".mp4") for p in sel)
        print(f"Warehouse_{sid:03d}: {n_mp4} videos, {len(sel)} files, {size / 1e9:.2f} GB", flush=True)
        plan += [(p, listing[p]) for p in sel]
    total = sum(s for _, s in plan)
    print(f"total: {len(plan)} files, {total / 1e9:.2f} GB", flush=True)
    if args.dry_run:
        return

    todo = []
    for p, s in plan:
        local = os.path.join(args.root, p)
        if os.path.isfile(local) and os.path.getsize(local) == s:
            continue
        todo.append((p, s))
    print(f"downloading {len(todo)} files ({sum(s for _, s in todo) / 1e9:.2f} GB) -> {args.root}", flush=True)

    def get(p):
        return hf_hub_download(REPO_ID, p, repo_type="dataset", local_dir=args.root)

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(get, p): (p, s) for p, s in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            p, s = futs[fut]
            try:
                local = fut.result()
                if os.path.getsize(local) != s:
                    failed.append(f"{p}: size {os.path.getsize(local)} != {s}")
            except Exception as e:  # report every failure at the end, then exit non-zero
                failed.append(f"{p}: {type(e).__name__}: {e}")
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done", flush=True)
    if failed:
        print("FAILED:\n  " + "\n  ".join(failed), file=sys.stderr)
        sys.exit(1)
    print("all files present and size-checked", flush=True)


if __name__ == "__main__":
    main()
