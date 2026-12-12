"""Requirement tests for the Colab pipeline helpers (stdlib unittest, no extra deps).

Run:  python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import fetch_data  # noqa: E402
import pipeline_utils  # noqa: E402

P = "MTMC_Tracking_2026/train/Warehouse_004"
REPO_LISTING = [
    f"{P}/calibration.json",
    f"{P}/ground_truth.json",
    f"{P}/map.png",
    f"{P}/videos/Camera_0000.mp4",
    f"{P}/videos/Camera_0018.mp4",
    f"{P}/depth_maps/Camera_0000.h5",
    "MTMC_Tracking_2026/train/Warehouse_005/videos/Camera_0000.mp4",
    "MTMC_Tracking_2026/train/Warehouse_005/calibration.json",
]


class TestSceneSplit(unittest.TestCase):
    def test_split_by_scene_number(self):
        self.assertEqual(fetch_data.scene_split(0), "train")
        self.assertEqual(fetch_data.scene_split(19), "train")
        self.assertEqual(fetch_data.scene_split(20), "val")
        self.assertEqual(fetch_data.scene_split(22), "val")
        self.assertEqual(fetch_data.scene_split(23), "test")
        self.assertEqual(fetch_data.scene_split(27), "test")

    def test_unknown_scene_is_an_error(self):
        with self.assertRaises(ValueError):
            fetch_data.scene_split(28)
        with self.assertRaises(ValueError):
            fetch_data.scene_split(-1)

    def test_scene_dir_name(self):
        self.assertEqual(fetch_data.scene_prefix(4), P)
        self.assertEqual(fetch_data.scene_prefix(26), "MTMC_Tracking_2026/test/Warehouse_026")


class TestSelectFiles(unittest.TestCase):
    def test_only_videos_calibration_and_gt_of_that_scene(self):
        got = fetch_data.select_files(REPO_LISTING, 4, with_gt=True)
        self.assertEqual(sorted(got), sorted([
            f"{P}/calibration.json",
            f"{P}/ground_truth.json",
            f"{P}/videos/Camera_0000.mp4",
            f"{P}/videos/Camera_0018.mp4",
        ]))

    def test_never_selects_depth(self):
        got = fetch_data.select_files(REPO_LISTING, 4, with_gt=True)
        self.assertFalse(any(p.endswith(".h5") or "depth" in p for p in got))

    def test_without_gt(self):
        got = fetch_data.select_files(REPO_LISTING, 4, with_gt=False)
        self.assertNotIn(f"{P}/ground_truth.json", got)
        self.assertIn(f"{P}/calibration.json", got)

    def test_scene_without_calibration_is_an_error(self):
        listing = [f"{P}/videos/Camera_0000.mp4"]
        with self.assertRaises(RuntimeError):
            fetch_data.select_files(listing, 4, with_gt=False)

    def test_scene_without_videos_is_an_error(self):
        listing = [f"{P}/calibration.json"]
        with self.assertRaises(RuntimeError):
            fetch_data.select_files(listing, 4, with_gt=False)


class TestDriveCache(unittest.TestCase):
    """A file downloaded once must be reused from the cache (Drive) in later sessions."""
    REL = f"{P}/videos/Camera_0000.mp4"
    DATA = b"x" * 1000

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.join(tmp.name, "session")   # wiped every Colab session
        self.cache = os.path.join(tmp.name, "drive")    # survives
        self.calls = []

    def download(self, rel):
        self.calls.append(rel)
        self._put(self.root, self.DATA)

    def _put(self, base, data):
        p = os.path.join(base, self.REL)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)

    def _size(self, base):
        p = os.path.join(base, self.REL)
        return os.path.getsize(p) if os.path.isfile(p) else None

    def ensure(self, **kw):
        kw.setdefault("cache", self.cache)
        return fetch_data.ensure_file(self.REL, len(self.DATA), self.root,
                                      download=self.download, **kw)

    def test_first_session_downloads_and_saves_to_cache(self):
        self.assertEqual(self.ensure(), "downloaded")
        self.assertEqual(self._size(self.root), 1000)
        self.assertEqual(self._size(self.cache), 1000)

    def test_next_session_copies_from_cache_without_downloading(self):
        self._put(self.cache, self.DATA)
        self.assertEqual(self.ensure(), "cache")
        self.assertEqual(self.calls, [])
        self.assertEqual(self._size(self.root), 1000)

    def test_broken_cache_file_is_redownloaded_and_replaced(self):
        self._put(self.cache, b"half")
        self.assertEqual(self.ensure(), "downloaded")
        self.assertEqual(self._size(self.cache), 1000)

    def test_file_already_in_session_fills_the_cache(self):
        self._put(self.root, self.DATA)
        self.assertEqual(self.ensure(), "present")
        self.assertEqual(self.calls, [])
        self.assertEqual(self._size(self.cache), 1000)

    def test_full_drive_does_not_stop_the_run(self):
        self.assertEqual(self.ensure(free_bytes=lambda d: 10), "downloaded (not cached: drive full)")
        self.assertEqual(self._size(self.root), 1000)
        self.assertIsNone(self._size(self.cache))

    def test_without_cache(self):
        self.assertEqual(self.ensure(cache=None), "downloaded")
        self.assertIsNone(self._size(self.cache))

    def test_truncated_download_is_an_error(self):
        with self.assertRaises(RuntimeError):
            fetch_data.ensure_file(self.REL, 2000, self.root, cache=self.cache, download=self.download)
        self.assertIsNone(self._size(self.cache))


class TestSkipOnnxPatch(unittest.TestCase):
    """TAO cv/__init__.py must not run its ONNX-export monkeypatch (breaks on new torch)."""
    ORIG = (
        "numbering = re.search(r\"x\", torch.__version__)\n"
        "if major_version >= 1 and minor_version >= 14:\n"
        "    from third_party.onnx.utils import _export\n"
        "    torch.onnx.utils._export = _export\n"
        "\n"
        "if major_version >= 2:\n"
        "    pass\n"
    )

    def _file(self, text):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = os.path.join(d.name, "__init__.py")
        with open(p, "w") as f:
            f.write(text)
        return p

    def _read(self, p):
        with open(p) as f:
            return f.read()

    def test_block_is_disabled_and_everything_else_kept(self):
        p = self._file(self.ORIG)
        self.assertEqual(pipeline_utils.skip_onnx_patch(p), "patched")
        out = self._read(p)
        self.assertNotIn("if major_version >= 1 and minor_version >= 14:", out)
        self.assertIn("if False:", out)
        self.assertIn("if major_version >= 2:", out)
        self.assertIn("from third_party.onnx.utils import _export", out)  # body untouched
        compile(out, p, "exec")

    def test_second_run_changes_nothing(self):
        p = self._file(self.ORIG)
        pipeline_utils.skip_onnx_patch(p)
        once = self._read(p)
        self.assertEqual(pipeline_utils.skip_onnx_patch(p), "already patched")
        self.assertEqual(self._read(p), once)

    def test_unknown_file_is_an_error(self):
        p = self._file("import torch\n")
        with self.assertRaises(ValueError):
            pipeline_utils.skip_onnx_patch(p)


class TestPlanChunks(unittest.TestCase):
    def test_whole_scene_when_chunk_is_zero(self):
        self.assertEqual(pipeline_utils.plan_chunks(9000, 0), [(0, 9000)])

    def test_even_split(self):
        self.assertEqual(pipeline_utils.plan_chunks(9000, 3000),
                         [(0, 3000), (3000, 6000), (6000, 9000)])

    def test_last_chunk_is_shorter(self):
        # Warehouse_022 has 9270 frames
        self.assertEqual(pipeline_utils.plan_chunks(9270, 3000),
                         [(0, 3000), (3000, 6000), (6000, 9000), (9000, 9270)])

    def test_bad_input_is_an_error(self):
        with self.assertRaises(ValueError):
            pipeline_utils.plan_chunks(0, 1800)
        with self.assertRaises(ValueError):
            pipeline_utils.plan_chunks(9000, -1)


class TestMergeChunks(unittest.TestCase):
    def _write(self, d, name, rows):
        p = os.path.join(d, name)
        with open(p, "w") as f:
            f.write("".join(r + "\n" for r in rows))
        return p

    def test_ids_from_different_chunks_never_collide_and_rows_are_kept(self):
        with tempfile.TemporaryDirectory() as d:
            # both chunks reuse instance id 7 (the instance bank restarts per chunk)
            a = self._write(d, "a.txt", ["4 0 7 0 1.00 2.00 0.80 0.5 0.5 1.8 0.10 0.9000",
                                         "4 1 3 1 5.00 6.00 1.00 1.2 2.5 2.0 1.57 0.8000"])
            b = self._write(d, "b.txt", ["4 0 7 1800 1.10 2.10 0.80 0.5 0.5 1.8 0.10 0.9500"])
            out = os.path.join(d, "merged.txt")
            n = pipeline_utils.merge_chunks([a, b], out)
            with open(out) as f:
                rows = [l.split() for l in f.read().splitlines()]
        self.assertEqual(n, 3)
        self.assertEqual(len(rows), 3)
        ids_a = {r[2] for r in rows[:2]}
        id_b = rows[2][2]
        self.assertNotIn(id_b, ids_a)
        # every other column is untouched
        self.assertEqual(rows[0][:2] + rows[0][3:], "4 0 0 1.00 2.00 0.80 0.5 0.5 1.8 0.10 0.9000".split())
        self.assertEqual(rows[2][3], "1800")

    def test_malformed_row_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            a = self._write(d, "a.txt", ["4 0 7 0 1.00"])
            with self.assertRaises(ValueError):
                pipeline_utils.merge_chunks([a], os.path.join(d, "m.txt"))

    def test_empty_chunk_is_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            a = self._write(d, "a.txt", [])
            out = os.path.join(d, "m.txt")
            self.assertEqual(pipeline_utils.merge_chunks([a], out), 0)


class TestParseDetA(unittest.TestCase):
    LOG = """
HOTA: prediction-cls_comb_cls_av    HOTA      DetA      AssA      DetRe     DetPr     AssRe     AssPr     LocA
COMBINED                           11.111    22.222    33.333    1         2         3         4         55.5
HOTA: prediction-cls_comb_det_av    HOTA      DetA      AssA      DetRe     DetPr     AssRe     AssPr     LocA
COMBINED                           40.5      42.16     38.0      50.1      60.2      40.3      70.4      80.5
"""

    def test_reads_detection_averaged_block(self):
        r = pipeline_utils.parse_hota(self.LOG, "cls_comb_det_av")
        self.assertAlmostEqual(r["DetA"], 42.16)
        self.assertAlmostEqual(r["HOTA"], 40.5)
        self.assertAlmostEqual(r["LocA"], 80.5)

    def test_missing_block_is_an_error(self):
        with self.assertRaises(ValueError):
            pipeline_utils.parse_hota("nothing here", "cls_comb_det_av")


if __name__ == "__main__":
    unittest.main()
