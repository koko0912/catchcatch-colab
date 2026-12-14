#!/usr/bin/env python3
"""Download only what inference needs from nvidia/PhysicalAI-SmartSpaces.

Per scene: videos/*.mp4 + calibration.json (+ ground_truth.json for train/val).
Depth (.h5, ~2.4 TB in total) and everything else are never selected.

    python scripts/fetch_data.py --scenes 22 26 --root /content/data           # download
    python scripts/fetch_data.py --scenes 4 5 11 15 16 22 --root . --dry-run   # list + sizes only
    python scripts/fetch_data.py --scenes 11 13 20 --root /content/data --gt-only  # GT for scoring

The dataset is gated: accept its terms on Hugging Face with your account and set
HF_TOKEN (in Colab: Secrets panel -> HF_TOKEN).

With --cache (or env DATA_CACHE), e.g. a Google Drive folder, every file is downloaded from
Hugging Face only once: later sessions copy it from the cache. If the cache has no room,
the run continues and the file is simply not cached.
"""
import argparse
import os
import shutil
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


def select_files(paths, sid: int, with_gt: bool, gt_only: bool = False):
    """From a repo listing, keep the scene's videos, calibration and (optionally) GT.

    gt_only: keep only ground_truth.json (for scoring, which needs no video)."""
    pre = scene_prefix(sid) + "/"
    if gt_only:
        keep = [p for p in paths if p == pre + "ground_truth.json"]
        if not keep:
            raise RuntimeError(f"Warehouse_{sid:03d}: ground_truth.json not found in the listing")
        return keep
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


def _has(path, size):
    return os.path.isfile(path) and os.path.getsize(path) == size


def _copy(src, dst):
    """Copy via a .part file so an interrupted copy is never mistaken for a full one."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst + ".part")
    os.replace(dst + ".part", dst)


def _free_bytes(folder):
    return shutil.disk_usage(folder).free


def ensure_file(rel, size, root, cache, download, free_bytes=_free_bytes):
    """Make <root>/<rel> exist with `size` bytes, using and filling <cache>/<rel>.

    Returns "present", "cache" or "downloaded", plus " (not cached: ...)" if saving failed.
    """
    local = os.path.join(root, rel)
    cached = os.path.join(cache, rel) if cache else None
    if _has(local, size):
        how = "present"
    elif cached and _has(cached, size):
        _copy(cached, local)
        how = "cache"
    else:
        download(rel)
        if not _has(local, size):
            got = os.path.getsize(local) if os.path.isfile(local) else "missing"
            raise RuntimeError(f"{rel}: downloaded size {got} != {size}")
        how = "downloaded"
    if cached and not _has(cached, size):
        os.makedirs(cache, exist_ok=True)
        if free_bytes(cache) < size:
            return how + " (not cached: drive full)"
        try:
            _copy(local, cached)
        except OSError as e:  # the data is usable; only the cache write failed
            return how + f" (not cached: {e})"
    return how


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", type=int, nargs="+", required=True, help="scene numbers, e.g. 4 5 22")
    ap.add_argument("--root", required=True, help="download root; files land in <root>/MTMC_Tracking_2026/...")
    ap.add_argument("--no-gt", action="store_true", help="skip ground_truth.json")
    ap.add_argument("--gt-only", action="store_true", help="only ground_truth.json (for scoring)")
    ap.add_argument("--dry-run", action="store_true", help="only list files and sizes")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default=os.environ.get("DATA_CACHE") or None,
                    help="persistent folder (e.g. on Google Drive); default: env DATA_CACHE")
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    plan = []
    for sid in args.scenes:
        listing = list_scene(api, sid)
        sel = select_files(listing.keys(), sid, with_gt=not args.no_gt and scene_split(sid) != "test",
                           gt_only=args.gt_only)
        size = sum(listing[p] for p in sel)
        n_mp4 = sum(p.endswith(".mp4") for p in sel)
        print(f"Warehouse_{sid:03d}: {n_mp4} videos, {len(sel)} files, {size / 1e9:.2f} GB", flush=True)
        plan += [(p, listing[p]) for p in sel]
    total = sum(s for _, s in plan)
    print(f"total: {len(plan)} files, {total / 1e9:.2f} GB", flush=True)
    if args.dry_run:
        return

    print(f"-> {args.root}" + (f" (cache: {args.cache})" if args.cache else ""), flush=True)

    def download(rel):
        hf_hub_download(REPO_ID, rel, repo_type="dataset", local_dir=args.root)

    failed, how = [], {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(ensure_file, p, s, args.root, args.cache, download): p for p, s in plan}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
                how[r] = how.get(r, 0) + 1
            except Exception as e:  # report every failure at the end, then exit non-zero
                failed.append(f"{futs[fut]}: {type(e).__name__}: {e}")
            if i % 10 == 0 or i == len(plan):
                print(f"  {i}/{len(plan)} done", flush=True)
    print(" | ".join(f"{k}: {v}" for k, v in sorted(how.items())), flush=True)
    if any("not cached" in k for k in how):
        print("WARNING: some files were NOT saved to the cache; next session downloads them again",
              flush=True)
    if failed:
        print("FAILED:\n  " + "\n  ".join(failed), file=sys.stderr)
        sys.exit(1)
    print("all files present and size-checked", flush=True)


if __name__ == "__main__":
    main()
