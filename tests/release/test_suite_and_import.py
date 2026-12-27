"""Offline tests for device-tests.sh, target-suite.sh, and llama-release.sh."""

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPTS = os.path.join(ROOT, "scripts")


def write(path, text, executable=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    if executable:
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IRUSR)


class SuiteAndImportTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="suite-import-test-")

    def tearDown(self):
        shutil.rmtree(self.d)

    def _make_fake_pkg(self, pkg_dir, mode="pass"):
        os.makedirs(pkg_dir, exist_ok=True)
        write(os.path.join(pkg_dir, "BUILD_INFO.txt"), "build-id: fake\n")
        run_sh = f"""#!/bin/sh
tool=$1; shift
if [ "$tool" = "test-backend-ops-hex" ]; then
    sub=$1
    if [ "$sub" = "support" ]; then
        echo "  ADD(type=f32): SUPPORTED"
        echo "  SIN(type=f32): NOT SUPPORTED"
        [ "{mode}" = "no_whole_graph" ] || echo "  MUL_MAT_FUSION(type=q8_0): SUPPORTED"
        echo "  MUL_MAT_GLU(type=q8_0): SUPPORTED"
        echo "  ggml_internal_fake(ne=[1,1,1,1]): SUPPORTED"
        [ "{mode}" != "support_crash" ] || exit 139
        exit 0
    fi
    op=""
    while [ $# -gt 0 ]; do
        if [ "$1" = "-o" ]; then op=$2; break; fi
        shift
    done
    echo "fwht=${{GGML_HEXAGON_MM_FWHT-unset}}"
    if [ "$op" = "SIN" ]; then
        echo "0/0 tests passed"
        echo "no test case ran: the selected test cases are not supported"
        exit 1
    fi
    if [ "{mode}" = "crash" ] && [ "$op" = "ADD" ]; then
        echo "Segmentation fault"
        exit 139
    fi
    if [ "{mode}" = "unknown_fail" ] && [ "$op" = "ADD" ]; then
        echo "ggml-hex: HTP0 profile-op ADD|1 -> 1|f32 -> f32|x|usec 10 cycles 1"
        echo "[ADD] ERR = 0.5 > 0.0000001   ADD(type=f32,ne=[1,1,1,1]): FAIL"
        echo "Failing tests:"
        echo "  ADD(type=f32,ne=[1,1,1,1])"
        echo "9/10 tests passed"
        exit 1
    fi
    if [ "$op" = "FLASH_ATTN_EXT" ]; then
        kernel=hvx
        if [ "${{GGML_HEXAGON_FA_SELECT-}}" = "3" ]; then
            kernel=hmx-w8a8-pipe
            [ "{mode}" != "fa_fallback" ] || kernel=hmx-f16-pipe
        fi
        echo "ggml-hex: HTP0 profile-op $op|q x k x v|1 -> 1|f32 x q8_0 x q8_0 -> f32|x|$kernel nhvx 4|usec 10 cycles 1"
    else
        echo "ggml-hex: HTP0 profile-op $op|1 -> 1|f32 -> f32|x|usec 10 cycles 1"
    fi
    echo "10/10 tests passed"
    echo "2/2 backends passed"
    exit 0
fi
if [ "$tool" = "test-hexagon-mm-rows" ]; then
    if [ "{mode}" = "rows_fail" ]; then echo "FAIL"; exit 1; fi
    echo "PASS"
    exit 0
fi
if [ "$tool" = "test-hexagon-split-norm" ] && [ "{mode}" = "split_fail" ]; then exit 1; fi
if [ "$tool" = "test-hexagon-metadata" ]; then
    echo "OK, 64 graphs on HTP0"
    exit 0
fi
exit 0
"""
        write(os.path.join(pkg_dir, "run.sh"), run_sh, executable=True)
        write(os.path.join(pkg_dir, "run-asr.sh"), "#!/bin/sh\nexit 0\n", executable=True)

    def _stage_scripts(self, base):
        sdir = os.path.join(base, "scripts")
        tdir = os.path.join(base, "tests")
        os.makedirs(sdir, exist_ok=True)
        for name in ("device-tests.sh", "target-suite.sh", "verdict.py", "op-budget.py"):
            shutil.copy2(os.path.join(SCRIPTS, name), os.path.join(sdir, name))
        write(os.path.join(tdir, "known-failures.txt"), "")
        write(os.path.join(tdir, "known-over-budget.txt"), "")
        return sdir

    def test_device_tests_rejects_missing_w8a8_coverage(self):
        pkg = os.path.join(self.d, "pkg")
        self._make_fake_pkg(pkg, mode="fa_fallback")
        result = subprocess.run(
            ["sh", os.path.join(SCRIPTS, "device-tests.sh"), pkg, os.path.join(self.d, "out"), "--ops"],
            env=dict(os.environ, TEST_PAUSE="0"), capture_output=True, text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FLASH_ATTN_EXT_W8A8 did not exercise the requested kernel", result.stdout)
        self.assertIn("hmx-f16=1 hmx-w8a8-q8=0", result.stdout)

    def test_device_tests_ops_detects_crash_and_accepts_unsupported(self):
        pkg_ok = os.path.join(self.d, "pkg_ok")
        self._make_fake_pkg(pkg_ok, mode="pass")
        out_ok = os.path.join(self.d, "out_ok")
        env = dict(os.environ, TEST_PAUSE="0")
        env.pop("GGML_HEXAGON_MM_FWHT", None)
        # a sleep that only records: no pause after SIN, which has no supported case
        slept, bindir = os.path.join(self.d, "slept"), os.path.join(self.d, "bin")
        os.makedirs(bindir)
        write(os.path.join(bindir, "sleep"), f'#!/bin/sh\necho "$1" >> "{slept}"\n')
        os.chmod(os.path.join(bindir, "sleep"), 0o755)
        r_ok = subprocess.run(
            ["sh", os.path.join(SCRIPTS, "device-tests.sh"), pkg_ok, out_ok, "--ops"],
            env=dict(env, TEST_PAUSE="7", PATH=bindir + os.pathsep + env["PATH"]), capture_output=True, text=True,
        )
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        self.assertIn("test SIN rc=1", r_ok.stdout)
        self.assertFalse(os.path.exists(slept))
        for name, fwht in (("MUL_MAT_GLU_FWHT0", "0"), ("MUL_MAT_GLU", "unset")):
            with open(os.path.join(out_ok, f"test_{name}.log"), encoding="utf-8") as f:
                log = f.read()
            self.assertIn(f"fwht={fwht}\n", log)
            self.assertIn("profile-op MUL_MAT_GLU|", log)

        pkg_crash = os.path.join(self.d, "pkg_crash")
        self._make_fake_pkg(pkg_crash, mode="crash")
        out_crash = os.path.join(self.d, "out_crash")
        r_crash = subprocess.run(
            ["sh", os.path.join(SCRIPTS, "device-tests.sh"), pkg_crash, out_crash, "--ops"],
            env=env, capture_output=True, text=True,
        )
        self.assertNotEqual(r_crash.returncode, 0)

    def test_device_tests_ops_runs_whole_graph_tests(self):
        env = dict(os.environ, TEST_PAUSE="0")
        for mode, rc in (("pass", 0), ("no_whole_graph", 1), ("support_crash", 1)):
            pkg, out = os.path.join(self.d, "pkg_" + mode), os.path.join(self.d, "out_" + mode)
            self._make_fake_pkg(pkg, mode=mode)
            r = subprocess.run(["sh", os.path.join(SCRIPTS, "device-tests.sh"), pkg, out, "--ops"],
                               env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, rc, r.stdout + r.stderr)
            with open(os.path.join(out, "summary.txt"), encoding="utf-8") as f:
                summary = f.read()
            for op in ("MUL_MAT_FUSION", "MUL_MAT_FUSION_FWHT0", "ggml_internal_fake"):
                self.assertEqual(f"test {op} rc=0" in summary, rc == 0, summary)
            self.assertEqual("lists no whole-graph tests" in summary, mode == "no_whole_graph", summary)
            self.assertEqual("the support run failed" in summary, mode == "support_crash", summary)

    def test_target_suite_stops_on_ops_verdict_failure(self):
        sdir = self._stage_scripts(self.d)
        pkg = os.path.join(self.d, "pkg")
        kit = os.path.join(self.d, "kit")
        out = os.path.join(self.d, "res")
        os.makedirs(kit, exist_ok=True)
        self._make_fake_pkg(pkg, mode="unknown_fail")
        env = dict(os.environ, TEST_PAUSE="0")
        env.pop("GGML_HEXAGON_MM_FWHT", None)
        r = subprocess.run(
            ["sh", os.path.join(sdir, "target-suite.sh"), "--evk", pkg, "-", kit, out, "ops", "long"],
            env=env, capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        with open(os.path.join(out, "steps.txt"), encoding="utf-8") as f:
            steps = f.read()
        self.assertIn("STOP ops: verdict failed", steps)
        self.assertNotIn("long ", steps)

    def test_target_suite_ops_runs_mm_rows(self):
        sdir = self._stage_scripts(self.d)
        kit = os.path.join(self.d, "kit")
        os.makedirs(kit, exist_ok=True)
        env = dict(os.environ, TEST_PAUSE="0")
        for mode, rc, rows_rc in (("pass", 0, 0), ("rows_fail", 1, 1), ("split_fail", 1, 0)):
            pkg = os.path.join(self.d, "pkg_" + mode)
            out = os.path.join(self.d, "res_" + mode)
            self._make_fake_pkg(pkg, mode=mode)
            r = subprocess.run(
                ["sh", os.path.join(sdir, "target-suite.sh"), "--evk", pkg, "-", kit, out, "ops", "extra"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, rc, r.stdout + r.stderr)
            with open(os.path.join(out, "ops", "summary.txt"), encoding="utf-8") as f:
                summary = f.read()
            self.assertIn(f"mm-rows rc={rows_rc}", summary)
            self.assertEqual(summary.count("\nsplit "), 5, summary)
            self.assertIn(f"split split-norm rc={int(mode == 'split_fail')}", summary)
            with open(os.path.join(out, "steps.txt"), encoding="utf-8") as f:
                steps = f.read()
            self.assertEqual("STOP ops: " in steps, rc != 0, steps)
            self.assertEqual("extra asr300" in steps, rc == 0, steps)

    def test_target_suite_stops_on_mm_rows_without_verdict(self):
        sdir = self._stage_scripts(self.d)
        os.remove(os.path.join(sdir, "verdict.py"))
        kit = os.path.join(self.d, "kit")
        os.makedirs(kit, exist_ok=True)
        pkg = os.path.join(self.d, "pkg")
        out = os.path.join(self.d, "res")
        self._make_fake_pkg(pkg, mode="rows_fail")
        r = subprocess.run(
            ["sh", os.path.join(sdir, "target-suite.sh"), "--evk", pkg, "-", kit, out, "ops", "extra"],
            env=dict(os.environ, TEST_PAUSE="0"), capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        with open(os.path.join(out, "steps.txt"), encoding="utf-8") as f:
            self.assertIn("STOP ops: mm-rows failed", f.read())

    def test_llama_release_review_ops_exits_3_on_review(self):
        repo = os.path.join(self.d, "repo")
        sub = os.path.join(repo, "llama.cpp")
        os.makedirs(repo, exist_ok=True)
        os.makedirs(sub, exist_ok=True)

        def git(cwd, *args):
            return subprocess.run(
                ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                cwd=cwd, check=True, capture_output=True, text=True,
            ).stdout.strip()

        git(sub, "init", "-q")
        kparams = os.path.join(sub, "ggml", "src", "ggml-hexagon", "htp-kparams.cpp")
        write(kparams, "case GGML_OP_ADD: return HTP_OP_ADD;\n")
        git(sub, "add", ".")
        git(sub, "commit", "-q", "-m", "old")
        old_rev = git(sub, "rev-parse", "HEAD")

        write(kparams, "case GGML_OP_ADD: return HTP_OP_ADD;\ncase GGML_OP_NEW_OP: return HTP_OP_NEW_OP;\n")
        git(sub, "add", ".")
        git(sub, "commit", "-q", "-m", "new")
        new_rev = git(sub, "rev-parse", "HEAD")

        git(repo, "init", "-q")
        write(os.path.join(repo, "ggml", "src", "ggml-hexagon", "htp-budget.cpp"), "case GGML_OP_ADD:\n")
        write(os.path.join(repo, "scripts", "op-budget.py"), "\"ADD\"\n")
        shutil.copy2(os.path.join(SCRIPTS, "llama-release.sh"), os.path.join(repo, "scripts", "llama-release.sh"))
        git(repo, "add", ".")
        git(repo, "commit", "-q", "-m", "super")

        r_review = subprocess.run(
            ["bash", os.path.join(repo, "scripts", "llama-release.sh"), "review-ops", old_rev, new_rev, repo],
            cwd=repo, capture_output=True, text=True,
        )
        self.assertEqual(r_review.returncode, 3, r_review.stdout + r_review.stderr)
        self.assertIn("NEW_OP", r_review.stdout)

        write(os.path.join(repo, "ggml", "src", "ggml-hexagon", "htp-budget.cpp"),
              "case GGML_OP_ADD:\ncase GGML_OP_NEW_OP:\n")
        r_ok = subprocess.run(
            ["bash", os.path.join(repo, "scripts", "llama-release.sh"), "review-ops", old_rev, new_rev, repo],
            cwd=repo, capture_output=True, text=True,
        )
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)


if __name__ == "__main__":
    unittest.main()
