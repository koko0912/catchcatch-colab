"""Requirement tests for the evaluation helpers (stdlib unittest, no extra deps).

Run:  python -m unittest discover -s tests -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(__file__)
SCRIPTS = os.path.join(HERE, "..", "scripts")
sys.path.insert(0, SCRIPTS)

import eval_utils  # noqa: E402
import fetch_data  # noqa: E402
import make_gt  # noqa: E402


def obj(t, oid, loc=(1.0, 2.0, 0.85), scale=(0.5, 0.6, 1.7), yaw=0.3):
    return {"object type": t, "object id": oid, "3d location": list(loc),
            "3d bounding box scale": list(scale), "3d bounding box rotation": [0.0, 0.0, yaw]}


def write_scene(root, name, frames):
    d = os.path.join(root, name)
    os.makedirs(d)
    p = os.path.join(d, "ground_truth.json")
    with open(p, "w") as f:
        json.dump(frames, f)
    return p


class TestMakeGt(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.gt11 = write_scene(self.tmp, "Warehouse_011", {
            "0": [obj("Person", 5), obj("PalletTruck", 9)],
            "1": [obj("Forklift", 7, yaw=-1.5)],
        })
        self.gt20 = write_scene(self.tmp, "Warehouse_020", {"0": [obj("AgilityDigit", 3)]})
        self.out = os.path.join(self.tmp, "gt.txt")
        self.map = os.path.join(self.tmp, "map.json")

    def lines(self):
        with open(self.out) as f:
            return f.read().splitlines()

    def test_rows_are_11_fields_single_space_official_ids(self):
        make_gt.main(self.out, self.map, [f"011:{self.gt11}", f"20:{self.gt20}"])
        rows = self.lines()
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertEqual(len(r.split(" ")), 11, r)   # the evaluator splits on one space
        self.assertEqual(rows[0].split(" ")[:4], ["11", "0", "5", "0"])
        self.assertEqual(rows[1].split(" ")[1], "6")     # PalletTruck = 6 (2026 official)
        self.assertEqual(rows[2].split(" ")[:4], ["11", "1", "7", "1"])
        self.assertAlmostEqual(float(rows[2].split(" ")[10]), -1.5)

    def test_scene_map_keys_have_no_leading_zero(self):
        make_gt.main(self.out, self.map, [f"011:{self.gt11}", f"20:{self.gt20}"])
        with open(self.map) as f:
            self.assertEqual(json.load(f), {"11": "Warehouse_011", "20": "Warehouse_020"})

    def test_box_values_kept_to_4_decimals(self):
        make_gt.main(self.out, self.map, [f"20:{self.gt20}"])
        f = self.lines()[0].split(" ")
        self.assertEqual(f[4:10], ["1.0000", "2.0000", "0.8500", "0.5000", "0.6000", "1.7000"])

    def test_unknown_object_type_stops(self):
        bad = write_scene(self.tmp, "Warehouse_001", {"0": [obj("Crate", 1)]})
        with self.assertRaises(SystemExit) as cm:
            make_gt.main(self.out, self.map, [f"1:{bad}"])
        self.assertIn("Crate", str(cm.exception.code))

    def test_cli_exit_code_on_unknown_type(self):
        bad = write_scene(self.tmp, "Warehouse_002", {"0": [obj("Crate", 1)]})
        r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "make_gt.py"), self.out, self.map,
                            f"2:{bad}"], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)


class TestFetchGtOnly(unittest.TestCase):
    P = "MTMC_Tracking_2026/train/Warehouse_011"
    LISTING = [f"{P}/calibration.json", f"{P}/ground_truth.json", f"{P}/videos/Camera_0000.mp4",
               f"{P}/depth_maps/Camera_0000.h5"]

    def test_gt_only_selects_only_the_gt_file(self):
        self.assertEqual(fetch_data.select_files(self.LISTING, 11, with_gt=True, gt_only=True),
                         [f"{self.P}/ground_truth.json"])

    def test_gt_only_without_gt_is_an_error(self):
        listing = [p for p in self.LISTING if not p.endswith("ground_truth.json")]
        with self.assertRaises(RuntimeError):
            fetch_data.select_files(listing, 11, with_gt=True, gt_only=True)

    def test_default_selection_unchanged(self):
        sel = fetch_data.select_files(self.LISTING, 11, with_gt=True)
        self.assertEqual(sorted(sel), sorted(self.LISTING[:3]))


LOG_PASS = """26/12/14 - Evaluating all BEV sensors on class Person.
26/12/14 - Evaluating all BEV sensors on class PalletTruck.
26/12/14 - Final HOTA: 99.99999
26/12/14 - Final DetA: 100.0
26/12/14 - Final AssA: 100.0
26/12/14 - Final LocA: 99.99
"""
LOG_SKIP = """26/12/14 - Skipping class folder 'PalletTruck' as it was not found.
26/12/14 - Final HOTA: 100.0
"""


class TestEvalLogParsing(unittest.TestCase):
    def test_parse_final_scores(self):
        s = eval_utils.parse_final(LOG_PASS)
        self.assertAlmostEqual(s["HOTA"], 99.99999)
        self.assertEqual(set(s), {"HOTA", "DetA", "AssA", "LocA"})

    def test_missing_final_line_is_an_error(self):
        with self.assertRaises(ValueError):
            eval_utils.parse_final("Traceback ...\nValueError: boom\n")

    def test_class_scored_vs_skipped(self):
        self.assertTrue(eval_utils.class_scored(LOG_PASS, "PalletTruck"))
        self.assertFalse(eval_utils.class_skipped(LOG_PASS, "PalletTruck"))
        self.assertFalse(eval_utils.class_scored(LOG_SKIP, "PalletTruck"))
        self.assertTrue(eval_utils.class_skipped(LOG_SKIP, "PalletTruck"))


class TestGtTransforms(unittest.TestCase):
    ROWS = ["11 0 5 0 1.0 2.0 0.85 0.5 0.6 1.7 0.3",
            "20 6 9 299 3.0 4.0 0.5 1.0 2.0 1.0 0.0",
            "20 1 7 300 5.0 6.0 1.0 1.2 2.3 2.1 1.5"]

    def test_cut_frames_keeps_frames_below_limit(self):
        self.assertEqual(eval_utils.cut_frames(self.ROWS, 300), self.ROWS[:2])

    def test_shift_x_moves_only_x(self):
        out = eval_utils.shift_x(self.ROWS[:1], 5.0)[0].split(" ")
        self.assertAlmostEqual(float(out[4]), 6.0)
        self.assertEqual(out[:4] + out[5:], self.ROWS[0].split(" ")[:4] + self.ROWS[0].split(" ")[5:])
        self.assertEqual(len(out), 11)

    def test_drop_class(self):
        self.assertEqual(eval_utils.drop_class(self.ROWS, 6), [self.ROWS[0], self.ROWS[2]])

    def test_keep_scenes(self):
        self.assertEqual(eval_utils.keep_scenes(self.ROWS, {20}), self.ROWS[1:])


class TestClassesPatch(unittest.TestCase):
    ORIGINAL = '''CLASS_LIST = [
    'Person',
    'Crate',
    'FourierGR1T2',
    'AgilityDigit',
]


map_class_id_to_class_name = {
    0: "Person",
    5: "AgilityDigit",
    6: "Crate",
    7: "Basket",
}
'''

    def test_patch_maps_6_to_pallettruck_and_lists_it(self):
        out = eval_utils.patch_classes(self.ORIGINAL)
        ns = {}
        exec(out, ns)
        self.assertEqual(ns["map_class_id_to_class_name"][6], "PalletTruck")
        self.assertIn("PalletTruck", ns["CLASS_LIST"])

    def test_patch_is_idempotent(self):
        once = eval_utils.patch_classes(self.ORIGINAL)
        self.assertEqual(eval_utils.patch_classes(once), once)

    def test_unexpected_file_is_an_error(self):
        with self.assertRaises(ValueError):
            eval_utils.patch_classes("CLASS_LIST = []\n")


class TestPytorch3dStdPatch(unittest.TestCase):
    # excerpt of pytorch3d@75ebeea setup.py
    SRC = ('    extra_compile_args = {"cxx": ["-std=c++17"]}\n'
           '        if os.name != "nt":\n'
           '            nvcc_args.append("-std=c++17")\n')

    def test_every_cxx17_flag_becomes_cxx20(self):
        out = eval_utils.patch_p3d_std(self.SRC)
        self.assertNotIn("c++17", out)
        self.assertEqual(out.count('"-std=c++20"'), 2)
        self.assertEqual(out.replace("c++20", "c++17"), self.SRC)   # nothing else touched

    def test_idempotent(self):
        once = eval_utils.patch_p3d_std(self.SRC)
        self.assertEqual(eval_utils.patch_p3d_std(once), once)

    def test_no_std_flag_is_an_error(self):
        with self.assertRaises(ValueError):
            eval_utils.patch_p3d_std("extra_compile_args = {}\n")


if __name__ == "__main__":
    unittest.main()
