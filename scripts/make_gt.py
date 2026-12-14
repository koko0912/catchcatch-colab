"""ground_truth.json -> 공식 평가기용 11열 gt txt + 장면 번호 json.

usage: python make_gt.py OUT_GT.txt OUT_MAP.json 11:/path/Warehouse_011/ground_truth.json [13:... 20:...]
- 장면 번호는 0을 떼고 씁니다(011 -> 11). 평가기가 json 키와 gt 첫 열을 글자 그대로 맞추기 때문입니다.
- 모든 프레임, 소수 4자리. 클래스 번호는 2026 공식(6 = PalletTruck).
- 모르는 object type이 나오면 멈춥니다(조용히 빼지 않음).
"""
import json
import sys

TYPE2CID = {"Person": 0, "Forklift": 1, "NovaCarter": 2, "Transporter": 3,
            "FourierGR1T2": 4, "AgilityDigit": 5, "PalletTruck": 6}


def main(out_gt, out_map, pairs):
    scene_map = {}
    with open(out_gt, "w", newline="\n") as fo:
        for pair in pairs:
            sid, path = pair.split(":", 1)
            sid = str(int(sid))
            with open(path) as fj:
                gt = json.load(fj)
            types = {o["object type"] for objs in gt.values() for o in objs}
            unknown = sorted(types - TYPE2CID.keys())
            if unknown:
                sys.exit(f"ERROR scene {sid}: unknown object types {unknown} -- add them to TYPE2CID")
            n = 0
            for f in sorted(gt, key=int):
                for o in gt[f]:
                    x, y, z = o["3d location"]
                    w, l, h = o["3d bounding box scale"]
                    yaw = o["3d bounding box rotation"][2]
                    fo.write(f"{sid} {TYPE2CID[o['object type']]} {int(o['object id'])} {int(f)} "
                             f"{x:.4f} {y:.4f} {z:.4f} {w:.4f} {l:.4f} {h:.4f} {yaw:.5f}\n")
                    n += 1
            frames = [int(k) for k in gt]
            scene_map[sid] = path.replace("\\", "/").rstrip("/").split("/")[-2]
            print(f"scene {sid} ({scene_map[sid]}): {n} rows, frames {min(frames)}-{max(frames)}")
    with open(out_map, "w") as fm:
        json.dump(scene_map, fm, indent=1)
    print(f"-> {out_gt}, {out_map}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
