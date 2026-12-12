#!/usr/bin/env python3
"""Small helpers used by run_scene.sh and smoke_w022.sh.

    python scripts/pipeline_utils.py chunks <n_frames> <chunk>     -> "start end" per line
    python scripts/pipeline_utils.py merge <out> <chunk1> [<chunk2> ...]
    python scripts/pipeline_utils.py deta <hota_log>                -> prints DetA/HOTA/AssA/LocA
    python scripts/pipeline_utils.py skip-onnx-patch <tao cv/__init__.py>
"""
import sys

ID_STRIDE = 1_000_000  # per-chunk offset for object ids (instance bank restarts every chunk)


def plan_chunks(n_frames: int, chunk: int):
    """Split [0, n_frames) into consecutive [start, end) pieces of `chunk` frames (0 = whole)."""
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames}")
    if chunk < 0:
        raise ValueError(f"chunk must be >= 0, got {chunk}")
    if chunk == 0 or chunk >= n_frames:
        return [(0, n_frames)]
    return [(s, min(s + chunk, n_frames)) for s in range(0, n_frames, chunk)]


def merge_chunks(chunk_files, out_path):
    """Concatenate per-chunk predictions; offset object ids so chunks never share an id.

    Rows are the run_infer.py format: scene class id frame x y z w l h yaw [score].
    """
    n = 0
    with open(out_path, "w") as fo:
        for k, path in enumerate(chunk_files):
            with open(path) as fi:
                for ln, line in enumerate(fi, 1):
                    parts = line.split()
                    if not parts:
                        continue
                    if len(parts) not in (11, 12):
                        raise ValueError(f"{path}:{ln}: expected 11 or 12 columns, got {len(parts)}")
                    parts[2] = str(int(parts[2]) + k * ID_STRIDE)
                    fo.write(" ".join(parts) + "\n")
                    n += 1
    return n


def parse_hota(text: str, key: str = "cls_comb_det_av"):
    """Read the COMBINED row under 'HOTA: prediction-<key>' (same as GaugeAlign gauge_score.py)."""
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if l.startswith(f"HOTA: prediction-{key}"):
            for j in range(i + 1, min(i + 4, len(lines))):
                if lines[j].strip().startswith("COMBINED"):
                    v = lines[j].split()[1:]
                    return dict(HOTA=float(v[0]), DetA=float(v[1]), AssA=float(v[2]),
                                DetRe=float(v[3]), LocA=float(v[7]))
    raise ValueError(f"no 'HOTA: prediction-{key}' COMBINED row found")


ONNX_GUARD = "if major_version >= 1 and minor_version >= 14:"
ONNX_SKIP = ("if False:  # catchcatch-colab: TAO's ONNX-export monkeypatch is skipped. It imports "
             "private torch.onnx modules removed in newer torch; inference never exports ONNX.")


def skip_onnx_patch(path):
    """Disable the ONNX-export monkeypatch block in TAO nvidia_tao_pytorch/cv/__init__.py."""
    with open(path) as f:
        s = f.read()
    if ONNX_SKIP in s:
        return "already patched"
    if s.count(ONNX_GUARD) != 1:
        raise ValueError(f"{path}: expected exactly one '{ONNX_GUARD}' (TAO version changed?)")
    with open(path, "w") as f:
        f.write(s.replace(ONNX_GUARD, ONNX_SKIP))
    return "patched"


def _main(argv):
    if len(argv) >= 3 and argv[0] == "chunks":
        for s, e in plan_chunks(int(argv[1]), int(argv[2])):
            print(s, e)
    elif len(argv) >= 3 and argv[0] == "merge":
        print(merge_chunks(argv[2:], argv[1]))
    elif len(argv) == 2 and argv[0] == "deta":
        r = parse_hota(open(argv[1], encoding="utf-8", errors="ignore").read())
        print(" ".join(f"{k}={v:.2f}" for k, v in r.items()))
    elif len(argv) == 2 and argv[0] == "skip-onnx-patch":
        print(skip_onnx_patch(argv[1]))
    else:
        print(__doc__, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    _main(sys.argv[1:])
