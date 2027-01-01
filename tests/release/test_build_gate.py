"""Keep the documented toolchain and local candidate checks in sync."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/release-build.sh"


class BuildGate(unittest.TestCase):
    def test_manifest_instructions(self):
        manifest = json.loads((ROOT / "ggml/src/ggml-hexagon/toolchain.json").read_text())
        readme = (ROOT / "README.md").read_text()
        sdk = manifest["hexagon"]
        self.assertIn(f"SDK build {sdk['sdk_builds'][0]} with tools {sdk['tools_version']}", readme)
        self.assertIn(f"NDK {manifest['targets']['android']['ndk_major']}", readme)

    @unittest.skipUnless(shutil.which("bash"), "no bash")
    def test_candidate_steps(self):
        usage = subprocess.run(["bash", SCRIPT], capture_output=True, text=True, timeout=10)
        self.assertNotEqual(usage.returncode, 0)
        self.assertIn("--only fusa,all,svcpu,host,sim,offline", usage.stderr)
        with tempfile.TemporaryDirectory() as out:
            sim = subprocess.run(["bash", SCRIPT, out, "--only", "sim"],
                                 capture_output=True, text=True, timeout=10)
            self.assertEqual(sim.returncode, 2)
            self.assertIn("--only fusa,sim", sim.stderr)
            self.assertFalse((Path(out) / "results.jsonl").exists())
