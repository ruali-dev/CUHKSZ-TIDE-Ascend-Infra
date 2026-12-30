"""Check the distribution wrapper independently of the deployment build."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build_tools"))
import bundle


class BundleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dist = self.root / "dist"
        self.dist.mkdir()
        self.output = self.dist / bundle.OUTPUT
        (self.root / "licenses").mkdir()
        (self.root / "configs").mkdir()
        reference = {}
        for key in ("v11-k4", "v12-k4", "v12-k5"):
            path = self.dist / (key + ".zip")
            with ZipFile(path, "w") as archive:
                archive.writestr("package/profile", key)
            reference[key] = {"zip": sha256(path.read_bytes()).hexdigest()}
        (self.root / "configs/reference.json").write_text(json.dumps(reference))
        for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "licenses/Apache-2.0.txt"):
            (self.root / name).write_bytes(name.encode())
        (self.dist / "unrelated.zip").write_bytes(b"private")
        (self.dist / "SHA256SUMS").write_bytes(b"includes unpacked files")
        paths = patch.multiple(bundle.build, ROOT=self.root, DIST=self.dist)
        paths.start()
        self.addCleanup(paths.stop)
        verify = patch.object(bundle.build, "build")
        self.check = verify.start()
        self.addCleanup(verify.stop)

    def test_contents_and_reproducibility(self):
        bundle.bundle()
        self.check.assert_called_once_with(verify=True)
        original = self.output.read_bytes()
        bundle.bundle()
        self.assertEqual(original, self.output.read_bytes())
        with ZipFile(self.output) as archive:
            names = ["v11-k4.zip", "v12-k4.zip", "v12-k5.zip", "LICENSE", "NOTICE",
                     "THIRD_PARTY_NOTICES.md", "licenses/Apache-2.0.txt"]
            self.assertEqual(archive.namelist(), names + ["SHA256SUMS"])
            lines = []
            for name in names:
                source = self.dist if name.endswith(".zip") else self.root
                data = (source / name).read_bytes()
                self.assertEqual(archive.read(name), data)
                lines.append(f"{sha256(data).hexdigest()}  {name}\n")
            self.assertEqual(archive.read("SHA256SUMS"), "".join(lines).encode())
        bundle.bundle(verify=True)

    def test_verify_rejects_extra_member_without_repair(self):
        bundle.bundle()
        with ZipFile(self.output, "a") as archive:
            archive.writestr("extra", b"extra")
        changed = self.output.read_bytes()
        with self.assertRaisesRegex(ValueError, "bundle mismatch"):
            bundle.bundle(verify=True)
        self.assertEqual(self.output.read_bytes(), changed)

    def test_reject_changed_zip_and_empty_notice(self):
        (self.root / "NOTICE").write_bytes(b" ")
        with self.assertRaisesRegex(ValueError, "empty notice"):
            bundle.bundle()
        (self.dist / "v11-k4.zip").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "ZIP changed"):
            bundle.bundle()
        self.assertFalse(self.output.exists())

    def test_upstream_failure_prevents_output(self):
        self.check.side_effect = ValueError("invalid deployment")
        with self.assertRaisesRegex(ValueError, "invalid deployment"):
            bundle.bundle()
        self.assertFalse(self.output.exists())
