"""Host checks of the quantized prefill and decode paths (needs a native C++ compiler, no device)."""
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HEX = os.path.join(ROOT, "ggml", "src", "ggml-hexagon")
GGML = os.path.join(ROOT, "llama.cpp", "ggml")
CXX = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
# HOST_CXX, not CXX: that one may name a cross compiler
CMD = shlex.split(os.environ.get("HOST_CXX") or CXX or "")


@unittest.skipUnless(CMD, "no C++ compiler")
class MmGeometry(unittest.TestCase):
    def test_geometry(self):
        self.compile_and_run("mm_geometry")

    def test_decode_pair(self):
        self.compile_and_run("mm_pair")

    def test_decode_prefetch_solver(self):
        # Discard unrelated kernels in htp-kparams.cpp so the test needs no libggml or SDK.
        strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
        for yield_in_ops in (False, True):
            with self.subTest(yield_in_ops=yield_in_ops):
                flags = ["-I", os.path.join(GGML, "include"), "-I", os.path.join(GGML, "src"),
                         "-ffunction-sections", "-fdata-sections", strip]
                if yield_in_ops:
                    flags.append("-DGGML_HEXAGON_HTP_YIELD_IN_OPS")
                self.compile_and_run("mm_prefetch", *flags)

    def test_mv_rounds(self):
        self.compile_and_run("mm_rounds")

    def compile_and_run(self, name, *flags):
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, name)
            subprocess.run(CMD + ["-std=c++17", "-O1", "-UNDEBUG", "-I", HEX, "-I", os.path.join(HEX, "htp"),
                                  *flags, os.path.join(ROOT, "tests", "release", name + ".cpp"), "-o", exe],
                           check=True, timeout=120)
            r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
