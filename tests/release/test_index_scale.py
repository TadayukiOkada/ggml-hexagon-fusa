"""Check index SCALE dispatch with real opnodes and no DSP or libggml."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HEX = ROOT / "ggml/src/ggml-hexagon"
GGML = ROOT / "llama.cpp/ggml"
CMD = shlex.split(os.environ.get("HOST_CXX") or shutil.which("c++") or shutil.which("clang++") or "")


@unittest.skipUnless(CMD, "no C++ compiler")
class IndexScale(unittest.TestCase):
    def test_routing(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "index_scale"
            subprocess.run(CMD + ["-std=c++17", "-O1", "-UNDEBUG", "-I", HEX, "-I", HEX / "htp",
                                  "-I", GGML / "include", "-I", GGML / "src",
                                  HERE / "index_scale.cpp", "-o", exe], check=True, timeout=120)
            subprocess.run([exe], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
