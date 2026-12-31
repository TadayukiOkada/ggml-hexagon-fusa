"""Run the real htp_vtcm_yield_impl and htp_batch_execute_op paths on the host, without the SDK."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE  = Path(__file__).resolve().parent
MAIN  = HERE.parents[1] / "ggml/src/ggml-hexagon/htp/main.c"
BATCH = HERE.parents[1] / "ggml/src/ggml-hexagon/htp/htp-preempt-batch.h"


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class PreemptYieldBatch(unittest.TestCase):
    def test_callback_yield_and_cpy_fence_vtcm_reacquire(self):
        main_src  = MAIN.read_text()
        batch_src = BATCH.read_text()

        i0 = main_src.index("static void htp_vtcm_yield_impl(struct htp_context * ctx, bool must_hold) {")
        i1 = main_src.index("void htp_vtcm_yield(", i0)
        yield_code = main_src[i0:i1]

        j0 = batch_src.index("static int htp_batch_skip_op(")
        j1 = batch_src.index("static void htp_batch_end(", j0)
        batch_code = batch_src[j0:j1]

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "preempt_yield_batch.inc").write_text(yield_code + "\n" + batch_code)
            exe = Path(d) / "preempt_yield_batch"
            subprocess.run(
                ["cc", "-std=c11", "-O1", "-UNDEBUG", "-Wall", "-Wextra", "-Werror",
                 "-Wno-unused-function", "-I", d, HERE / "preempt_yield_batch.c", "-o", exe],
                check=True, timeout=60,
            )
            subprocess.run([exe], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
