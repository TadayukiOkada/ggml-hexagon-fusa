"""Offline C++ checks for POOL_2D fractional padding, MUL_MAT_NX alias guard, and FP8 HVX budget."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HEX = ROOT / "ggml/src/ggml-hexagon"
GGML = ROOT / "llama.cpp/ggml"
CMD = shlex.split(os.environ.get("HOST_CXX") or shutil.which("c++") or shutil.which("clang++") or "")


@unittest.skipUnless(CMD, "no C++ compiler")
class PoolAndFusion(unittest.TestCase):
    def _compile_and_run(self, *extra_flags):
        strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "pool_and_fusion"
            subprocess.run(CMD + ["-std=c++17", "-O1", "-UNDEBUG", "-I", HEX, "-I", HEX / "htp",
                                  "-I", GGML / "include", "-I", GGML / "src",
                                  "-ffunction-sections", "-fdata-sections", strip,
                                  *extra_flags, HERE / "pool_and_fusion.cpp", "-o", exe],
                           check=True, timeout=120)
            subprocess.run([exe], check=True, timeout=30)

    def test_pool_2d_fractional_padding(self):
        self._compile_and_run("-DTEST_POOL")

    def test_fusion_and_fp8_budget(self):
        self._compile_and_run()


if __name__ == "__main__":
    unittest.main()
