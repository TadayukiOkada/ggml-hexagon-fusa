"""Regression tests for output/quality parity between AUTOPREEMPT=OFF and ON.

By design, autonomous preemption changes only resource scheduling and lifecycle
(VTCM/HMX preemption handling, session quarantine, and stats), never arithmetic,
tiling, VTCM usable size, or op routing. These tests guard both invariants:

1. Static source invariants:
   - Compute kernels and op-routing/budget files do not branch on autopreempt.
   - HMX descriptors execute exclusively inside htp_preempt_hmx_enter() (which
     clears the HMX accumulator in forced mode) ... syncht ... htp_preempt_hmx_leave(),
     and no compute kernel directly calls HAP_compute_res_hmx_lock*.
   - Cooperative and forced modes share htp_vtcm_usable_size() without shrinking
     usable VTCM in forced mode.
2. End-to-end offline tests for scripts/ap-parity.sh using mock packages:
   - Passes when ap0, ap1_coop (GGML_HEXAGON_AUTOPREEMPT=0), and ap1_forced
     (GGML_HEXAGON_AUTOPREEMPT=1) produce identical outputs.
   - Fails immediately on any output drift under GGML_HEXAGON_AUTOPREEMPT=1.
   - Rejects an ap0 package passed as the ap1 package.
"""

from pathlib import Path
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HEX_DIR = ROOT / "ggml/src/ggml-hexagon"
PARITY_SH = ROOT / "scripts/ap-parity.sh"

# Files allowed to reference AUTOPREEMPT / PREEMPT / preempt symbols.
# Compute kernels (matmul-*.c, flash-attn-ops.c, ssm-*.c, *-ops.c, etc.) and
# op-routing/budget files (htp-kparams.cpp, htp-budget.cpp) must stay out of this set
# so AP=ON and AP=OFF execute the exact same math and routing.
PREEMPT_ALLOWED_FILES = {
    "CMakeLists.txt",
    "ggml-hexagon.cpp",
    "htp-preempt-host.h",
    "htp-preempt-session.h",
    "htp/CMakeLists.txt",
    "htp/cpy-ops.c",  # only batch_err early-exit guard, verified separately below
    "htp/hmx-queue.c",
    "htp/hmx-queue.h",
    "htp/htp-ctx.h",
    "htp/htp-fence.h",
    "htp/htp-fusa-preempt-ops.h",
    "htp/htp-fusa-preempt.h",
    "htp/htp-ops.h",
    "htp/htp-preempt-batch-start.h",
    "htp/htp-preempt-batch.h",
    "htp/htp-preempt-hmx.h",
    "htp/htp-preempt-log.c",
    "htp/htp-preempt-log.h",
    "htp/htp-preempt-state.h",
    "htp/htp-preempt.h",
    "htp/htp_iface.idl",
    "htp/main.c",
    "stub/htp-drv-stub.cpp",
    "stub/htp_iface.h",
}

PREEMPT_TOKEN_RE = re.compile(r"\b\w*(?:AUTOPREEMPT|PREEMPT|preempt)\w*\b")


class PreemptParityStatic(unittest.TestCase):
    def test_compute_kernels_and_routing_do_not_branch_on_autopreempt(self):
        unexpected = {}
        for p in sorted(HEX_DIR.rglob("*")):
            if not p.is_file() or p.suffix not in {".c", ".cc", ".cpp", ".h", ".hpp", ".idl", ".txt"}:
                continue
            rel = p.relative_to(HEX_DIR).as_posix()
            if rel in PREEMPT_ALLOWED_FILES:
                continue
            hits = []
            for lineno, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                if PREEMPT_TOKEN_RE.search(line):
                    hits.append(f"{lineno}: {line.strip()}")
            if hits:
                unexpected[rel] = hits
        self.assertEqual(
            unexpected, {},
            f"Unexpected autopreempt references in compute/routing files (could cause AP=ON/OFF quality drift): {unexpected}",
        )

    def test_cpy_ops_only_checks_batch_err(self):
        cpy = (HEX_DIR / "htp/cpy-ops.c").read_text(errors="replace").splitlines()
        hits = [(i, ln.strip()) for i, ln in enumerate(cpy, 1) if PREEMPT_TOKEN_RE.search(ln)]
        self.assertTrue(hits, "expected batch_err check in cpy-ops.c")
        for lineno, line in hits:
            self.assertIn("preempt.batch_err", line, f"cpy-ops.c:{lineno} has non-batch_err preempt branch: {line}")

    def test_hmx_descriptor_boundary_guards(self):
        hmx_c = (HEX_DIR / "htp/hmx-queue.c").read_text()
        # Every HMX descriptor must execute between enter -> func -> syncht -> leave.
        m = re.search(
            r"htp_preempt_hmx_enter\(&q->hmx\);.*?d->func\(&q->th,\s*d->data\);.*?syncht.*?htp_preempt_hmx_leave\(&q->hmx\);",
            hmx_c,
            re.S,
        )
        self.assertIsNotNone(m, "hmx-queue.c must wrap d->func with enter, syncht, and leave")
        self.assertIn("mxclracc.hf", hmx_c, "hmx-queue.c must clear HMX accumulator on forced enter")

        hmx_h = (HEX_DIR / "htp/htp-preempt-hmx.h").read_text()
        self.assertIn("g->ops->clear_acc()", hmx_h, "htp_preempt_hmx_enter must invoke clear_acc() in forced mode")

        # No compute kernel outside hmx-queue.c may lock HMX directly.
        direct_hmx = []
        for p in sorted((HEX_DIR / "htp").rglob("*.c")):
            if p.name == "hmx-queue.c":
                continue
            if "HAP_compute_res_hmx_lock" in p.read_text(errors="replace"):
                direct_hmx.append(p.name)
        self.assertEqual(direct_hmx, [], f"direct HMX lock outside hmx-queue.c: {direct_hmx}")

    def test_vtcm_usable_size_shared_between_modes(self):
        fusa_h = (HEX_DIR / "htp/htp-fusa-preempt.h").read_text()
        self.assertIn("rt->vtcm_usable_size = htp_vtcm_usable_size(", fusa_h)
        host_cpp = (HEX_DIR / "ggml-hexagon.cpp").read_text()
        self.assertIn("htp_vtcm_usable_size(sess->vtcm_size)", host_cpp)

    def test_build_id_uses_commit_hash_not_git_describe(self):
        cmake = (ROOT / "cmake/build-id.cmake").read_text()
        self.assertIn("rev-parse --short=9 HEAD", cmake)
        self.assertNotIn("describe", cmake)

    def test_release_build_fusa_enables_autopreempt(self):
        rb = (ROOT / "scripts/release-build.sh").read_text()
        self.assertIn("-DGGML_HEXAGON_AUTOPREEMPT=ON", rb)


def _make_executable(path: Path, text: str):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _make_mock_pkg(root: Path, ap_on: bool, drift_on_forced: bool = False):
    root.mkdir(parents=True, exist_ok=True)
    tag = "ap1" if ap_on else "ap0"
    opt = "ON" if ap_on else "OFF"
    (root / "BUILD_INFO.txt").write_text(
        f"build-id:   test-deadbeef.1234567890ab.y1110.f.{tag}.sdk5.5.7.0.tools8.7.06.toolv87\n"
        f"GGML_HEXAGON_AUTOPREEMPT             {opt}\n"
    )
    drift_line = 'if [ "${GGML_HEXAGON_AUTOPREEMPT:-0}" = "1" ]; then echo "DRIFT"; fi' if drift_on_forced else ""
    _make_executable(
        root / "run.sh",
        f"""#!/bin/sh
tool=$1; shift
echo "$tool:${{GGML_HEXAGON_AUTOPREEMPT:-unset}}" >> "{root}/invocations.log"
case "$tool" in
    llama-completion)
        echo "Paris is the capital of France."
        {drift_line}
        ;;
    test-hexagon-mm-rows)
        echo "PASS"
        ;;
    test-hexagon-split-state|test-hexagon-split-norm|test-hexagon-index-split)
        echo "OK"
        ;;
    *)
        echo "unknown tool $tool" >&2
        exit 2 ;;
esac
""",
    )
    for b in ("test-hexagon-mm-rows", "test-hexagon-split-state", "test-hexagon-split-norm", "test-hexagon-index-split"):
        _make_executable(root / b, "#!/bin/sh\necho OK\n")
    asr_drift = 'if [ "${GGML_HEXAGON_AUTOPREEMPT:-0}" = "1" ]; then text="hello drift"; fi' if drift_on_forced else ""
    _make_executable(
        root / "run-asr.sh",
        f"""#!/bin/sh
echo "asr:${{GGML_HEXAGON_AUTOPREEMPT:-unset}}" >> "{root}/invocations.log"
text="hello world"
{asr_drift}
printf '{{"text": "%s"}}\\n' "$text"
""",
    )
    _make_executable(
        root / "run-sensevoice.sh",
        f"""#!/bin/sh
echo "sv:${{GGML_HEXAGON_AUTOPREEMPT:-unset}}" >> "{root}/invocations.log"
printf '{{"text": "sv ok"}}\\n'
{drift_line}
""",
    )


def _make_mock_kit(kit: Path):
    for rel in (
        "models/Qwen3-0.6B-Q4_0.gguf",
        "models/Qwen3.5-0.8B-Q4_0.gguf",
        "models/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf",
        "models/sensevoice-small-q8.gguf",
        "prompts/prompt12k.txt",
        "audio/ja_second.wav",
        "audio/input.wav",
        "audio/input30.wav",
        "audio/browser-captured.wav",
        "audio/short100.wav",
    ):
        p = kit / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("dummy\n")


@unittest.skipUnless(shutil.which("sh"), "no POSIX sh")
class ApParityScriptTest(unittest.TestCase):
    def test_passes_single_ap1_package_coop_vs_forced(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ap1, kit, out = tmp / "ap1", tmp / "kit", tmp / "out"
            _make_mock_pkg(ap1, ap_on=True, drift_on_forced=False)
            _make_mock_kit(kit)
            env = dict(os.environ, TEST_PAUSE="0")
            r = subprocess.run(
                ["sh", str(PARITY_SH), str(ap1), str(kit), str(out), "llm", "prefill", "rows", "split", "asr", "sv"],
                capture_output=True, text=True, timeout=60, env=env,
            )
            self.assertEqual(r.returncode, 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}")
            self.assertIn("RESULT PASS", (out / "summary.txt").read_text())
            ap1_log = (ap1 / "invocations.log").read_text()
            self.assertIn("llama-completion:0", ap1_log)
            self.assertIn("llama-completion:1", ap1_log)

    def test_passes_three_way_with_ref_ap0_package(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ap0, ap1, kit, out = tmp / "ap0", tmp / "ap1", tmp / "kit", tmp / "out"
            _make_mock_pkg(ap0, ap_on=False)
            _make_mock_pkg(ap1, ap_on=True, drift_on_forced=False)
            _make_mock_kit(kit)
            env = dict(os.environ, TEST_PAUSE="0")
            r = subprocess.run(
                ["sh", str(PARITY_SH), "--ref", str(ap0), str(ap1), str(kit), str(out), "llm", "asr"],
                capture_output=True, text=True, timeout=60, env=env,
            )
            self.assertEqual(r.returncode, 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}")
            self.assertIn("RESULT PASS", (out / "summary.txt").read_text())
            self.assertIn("llama-completion:unset", (ap0 / "invocations.log").read_text())
            self.assertIn("llama-completion:0", (ap1 / "invocations.log").read_text())
            self.assertIn("llama-completion:1", (ap1 / "invocations.log").read_text())

    def test_fails_when_forced_mode_drifts(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ap1, kit, out = tmp / "ap1", tmp / "kit", tmp / "out"
            _make_mock_pkg(ap1, ap_on=True, drift_on_forced=True)
            _make_mock_kit(kit)
            env = dict(os.environ, TEST_PAUSE="0")
            r = subprocess.run(
                ["sh", str(PARITY_SH), str(ap1), str(kit), str(out), "llm", "asr"],
                capture_output=True, text=True, timeout=60, env=env,
            )
            self.assertEqual(r.returncode, 1)
            summary = (out / "summary.txt").read_text()
            self.assertIn("DIFFERENT", summary)
            self.assertIn("RESULT FAIL", summary)

    def test_rejects_ap0_package_passed_as_ap1(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ap0, kit, out = tmp / "ap0", tmp / "kit", tmp / "out"
            _make_mock_pkg(ap0, ap_on=False)
            _make_mock_kit(kit)
            env = dict(os.environ, TEST_PAUSE="0")
            r = subprocess.run(
                ["sh", str(PARITY_SH), str(ap0), str(kit), str(out), "llm"],
                capture_output=True, text=True, timeout=30, env=env,
            )
            self.assertEqual(r.returncode, 2)
            self.assertIn("not built with GGML_HEXAGON_AUTOPREEMPT=ON", (out / "summary.txt").read_text())


if __name__ == "__main__":
    unittest.main()
