"""Exercise the installed distribution from outside the source tree."""

import subprocess
import sys
import tempfile
import unittest
from importlib.metadata import distribution
from pathlib import Path

import hsi_toolkit


class InstalledPackageTests(unittest.TestCase):
    def test_version_matches_distribution(self) -> None:
        self.assertEqual(hsi_toolkit.__version__, distribution("hsi-toolkit").version)

    def test_only_toolkit_is_packaged(self) -> None:
        files = distribution("hsi-toolkit").files
        if files is None:
            self.fail("Installed distribution has no file list")
        self.assertIn("hsi_toolkit/py.typed", {path.as_posix() for path in files})
        roots = {path.parts[0] for path in files if ".dist-info" not in path.parts[0]}
        self.assertEqual(roots, {"hsi_toolkit"})

    def test_isolated_import(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-I", "-c", "import hsi_toolkit"],
                cwd=directory, capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout + result.stderr, "")
            self.assertEqual(list(Path(directory).iterdir()), [])
