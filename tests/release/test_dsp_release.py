"""Run the DSP release path of htp/main.c on the host, without the SDK."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[1] / "ggml/src/ggml-hexagon/htp/main.c"
SECTIONS = [("#define HTP_MMAP_RELEASE_PENDING", "AEEResult htp_iface_open"),
            ("AEEResult htp_iface_mmap", "static inline void diag_phase"),
            ("static inline bool reuse_buf", "static void prep_op_bufs")]


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class DspRelease(unittest.TestCase):
    def test_failed_release(self):
        src = MAIN.read_text()
        with tempfile.TemporaryDirectory() as d:
            code = [src[(i := src.index(a)):src.index(b, i)] for a, b in SECTIONS]
            (Path(d) / "dsp_release.inc").write_text("\n".join(code))
            exe = Path(d) / "dsp_release"
            for arch in (73, 75, 81):
                with self.subTest(arch=arch):
                    subprocess.run(["cc", "-std=c11", "-O1", "-UNDEBUG", "-w", "-Wno-int-conversion",
                                    f"-D__HVX_ARCH__={arch}", "-I", d, HERE / "dsp_release.c", "-o", exe],
                                   check=True, timeout=60)
                    subprocess.run([exe], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
