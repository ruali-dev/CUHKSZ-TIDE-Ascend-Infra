"""Integration tests for release integrity, including accidental cross-profile uploads."""
from pathlib import Path, PurePosixPath
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "build_tools"), str(ROOT / "tools")]
import build
import check_config
import preflight


class ReleaseTests(unittest.TestCase):
    def test_form(self):
        for key in ("v11-k4", "v12-k4", "v12-k5"):
            sheet = preflight.worksheet(key, PurePosixPath("/example/site-packages"))
            for side in ("prefill", "decode"):
                self.assertTrue(sheet[side]["config"].endswith(f"/{side}-{key[-2:]}.yaml"))
            self.assertEqual(len(sheet["upload"]), 6 if key.startswith("v11") else 7)
            self.assertEqual(sheet["shared_arguments"]["max-model-len"], 1048576)
            self.assertEqual(sheet["environment"]["DP_SIZE_LOCAL"], "1")

    def test_width_and_file_names(self):
        profiles = build.assemble()
        p = profiles["v12-k5"]
        for name in ("decode-k5.yaml", "experimental.py", "fast_executor.py"):
            changed = {**p, name: profiles["v12-k4"][name.replace("k5", "k4")]}
            with self.assertRaises(ValueError):
                check_config.check(changed, 5)
        with self.assertRaises(ValueError):
            check_config.check({**p, "extra.py": b""})

    def test_reject_bad_mount(self):
        with self.assertRaises(ValueError):
            preflight.worksheet("v11-k4", PurePosixPath("site-packages"))

    def test_model_sizes(self):
        manifest = (ROOT / "configs/model-files.sha256").read_text().splitlines()
        self.assertEqual(len(manifest), 91)
        with self.assertRaisesRegex(ValueError, "missing file"):
            preflight.inspect_model(ROOT / "configs")
