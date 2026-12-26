"""Check the release clock and bounded SCALE and PAD transfers without the SDK."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
HTP = HERE.parents[1] / "ggml/src/ggml-hexagon/htp"


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class FusaRounds(unittest.TestCase):
    def test_qk_rows(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "qk_rows"
            subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-I", HTP,
                            HERE / "qk_rows.c", "-o", exe], check=True, timeout=60)
            subprocess.run([exe], check=True, timeout=10)

    def test_pad_copy(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "pad_copy"
            subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-I", HTP,
                            HERE / "pad_copy.c", "-o", exe], check=True, timeout=60)
            subprocess.run([exe], check=True, timeout=10)

    def test_clock_and_work_windows(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "fusa_rounds"
            for flags in ([], ["-DHTP_YIELD_IN_OPS"]):
                with self.subTest(flags=flags):
                    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", *flags, "-I", HTP,
                                    HERE / "fusa_rounds.c", "-o", exe], check=True, timeout=60)
                    subprocess.run([exe], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
