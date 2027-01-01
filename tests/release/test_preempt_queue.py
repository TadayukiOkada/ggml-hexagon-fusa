"""Exercise the DSP main loop and failed-session drain with a scripted queue."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
HEX = HERE.parents[1] / "ggml/src/ggml-hexagon"


def function(source, signature):
    start = source.index(signature)
    return source[start:source.index("\n}", start) + 2] + "\n"


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class PreemptQueue(unittest.TestCase):
    def test_main_queue_failure(self):
        batch = (HEX / "htp/htp-preempt-batch.h").read_text()
        main = (HEX / "htp/main.c").read_text()
        code = "".join(function(batch, signature) for signature in (
            "static inline bool htp_queue_is_timeout(",
            "static inline bool htp_queue_permanent_error(",
            "static inline bool htp_batch_stopping(",
            "static bool htp_queue_retry(",
            "static int htp_batch_answer_pending(",
            "static void htp_batch_serve_failed(",
        ))
        start = main.index("#define DSPQUEUE_POLL_TIMEOUT_USEC")
        code += main[start:main.index("static void htp_packet_callback(", start)]
        code += function(main, "static void htp_packet_callback(dspqueue_t queue, int error, void * context) {")
        code += function(main, "static void htp_main_thread(void * context) {")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "preempt_queue.inc").write_text(code)
            exe = Path(tmp) / "queue"
            subprocess.run(["cc", "-std=c11", "-O1", "-UNDEBUG", "-I", tmp, "-I", HEX,
                            "-I", HEX / "htp", "-I", HEX / "stub", HERE / "preempt_queue.c",
                            "-o", exe], check=True, timeout=60)
            subprocess.run([exe], check=True, timeout=10)
