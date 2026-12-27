#!/usr/bin/env python3
"""Offline tests of the yield count and exemptions in scripts/op-budget.py, on synthetic profile-op lines.

  python3 -m unittest discover -s tests/release -v
"""

import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "..", "scripts", "op-budget.py")

MM = ("0.01 D ggml-hex: HTP0 profile-op MUL_MAT|w x a -> o|1024:3584 x 1024:512 -> 3584:512|iq2_xxs x f32 -> f32|"
      "66:264 x 4:4096 -> 4:14336|hmx-tiled nhvx 4 vtcm 4725376|usec {usec} cycles 100 start 1 mhz 1470.8{tail}\n")
FA = ("0.02 D ggml-hex: HTP0 profile-op FLASH_ATTN_EXT|q x k x v -> o|256:512:8:1 x 256:1024:2:1 -> 256:8:512:1|"
      "f32 x f16 x f16 -> f32|4:8 x 2:8 -> 4:8|hmx-pipe nhvx 4 vtcm 8283776|usec {usec} cycles 100 start 1 mhz 1460.6{tail}\n")


def run(text, *args):
    return subprocess.run([sys.executable, SCRIPT, *args], input=text, capture_output=True, text=True)


class OpBudgetYieldsTest(unittest.TestCase):
    RESOURCE = ("ggml-hex: HTP0 profile-resource session response-max-us {response} requests {requests} "
                "pending-us {pending} hold-max-us 80000 releases 2\n")
    LONG_FA = FA.format(usec=80000, tail=" yields 0")

    def test_multi_head_layout_keeps_tag_and_yields(self):
        text = FA.format(usec=100, tail=" pmu [1,2,3,4,5,6,7,8] yields 2").replace(
            "vtcm 8283776", "vtcm 644736 plan_bc 256 plan_blocks 17 "
            "dsp_mh_bc 512 dsp_mh_blocks 9 dsp_mh_vtcm 3577344")
        r = run(text, "--fail", "--min-yields", "FLASH_ATTN_EXT:hmx-pipe=2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_response_budget_independent_of_op_time(self):
        text = self.LONG_FA + self.RESOURCE.format(response=60000, requests=1, pending=0)
        self.assertEqual(run(text, "--fail").returncode, 0)
        r = run(text, "--fail", "--response-budget-ms", "25")
        self.assertEqual(r.returncode, 1)
        self.assertIn("response-max-us 60000", r.stdout)

    def test_response_budget_repeated_counters_and_pending_peak(self):
        done = self.RESOURCE.format(response=24999, requests=1, pending=0)
        r = run(self.LONG_FA + done*2, "--fail", "--response-budget-ms", "25")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("requests 1,", r.stdout)
        pending = self.RESOURCE.format(response=0, requests=0, pending=25001)
        r = run(self.LONG_FA + pending + done, "--fail", "--response-budget-ms", "25")
        self.assertEqual(r.returncode, 1)
        self.assertIn("pending-max-us 25001", r.stdout)

    def test_contention_strict_boundary_and_diagnostics(self):
        for response, pending in [(25000, 0), (1, 25000)]:
            record = self.RESOURCE.format(response=response, requests=1, pending=pending)
            r = run(record + self.LONG_FA, "--fail", "--response-budget-ms", "25")
            self.assertEqual(r.returncode, 1)
            self.assertIn("over budget", r.stdout)
        r = run("HTP0 profile-resource broken\n" + self.LONG_FA, "--fail", "--response-budget-ms", "25")
        self.assertEqual(r.returncode, 1)
        self.assertIn("malformed profile-resource", r.stdout)
        self.assertNotIn("no profile-op", r.stderr)

    def test_contention_keeps_later_diagnostics(self):
        ok = self.RESOURCE.format(response=1, requests=1, pending=0)
        late = self.RESOURCE.format(response=30000, requests=1, pending=0).replace("HTP0", "HTP1")
        text = ok + "HTP0 profile-resource truncated\n" + late + self.LONG_FA
        for options, status in [(("--fail",), 1), ((), 0)]:
            r = run(text, "--response-budget-ms", "25", *options)
            self.assertEqual(r.returncode, status)
            self.assertIn("stdin:2: malformed profile-resource", r.stdout)
            self.assertIn("HTP1: over budget", r.stdout)
            self.assertIn("FLASH_ATTN_EXT", r.stdout)
        # Nor may a resource record hide an op on the same line, in either order.
        op = MM.format(usec=60000, tail=" yields 0").replace("MUL_MAT|", "SSM_CONV|").rstrip("\n")
        res = ok.rstrip("\n")
        for text in (f"{op} {res}\n", f"{res} {op}\n", f"{op} {res} {op}\n"):
            r = run(text, "--fail", "--response-budget-ms", "25")
            self.assertEqual(r.returncode, 1, text + r.stdout)
            self.assertRegex(r.stdout, r"!!.*SSM_CONV")
        r = run(op[:op.index("|usec")] + " " + res + "\n" + self.LONG_FA, "--fail", "--response-budget-ms", "25")
        self.assertEqual(r.returncode, 1)
        self.assertIn("malformed profile-op", r.stdout)
        # Concatenated resource records on one line must not hide a trailing violation or truncation.
        merged = ok.rstrip("\n") + " " + late
        r = run(merged + self.LONG_FA, "--fail", "--response-budget-ms", "25")
        self.assertEqual(r.returncode, 1)
        self.assertIn("HTP1: over budget", r.stdout)
        r = run(ok.rstrip("\n") + " HTP1 profile-resource truncated\n" + self.LONG_FA,
                "--fail", "--response-budget-ms", "25")
        self.assertEqual(r.returncode, 1)
        self.assertIn("malformed profile-resource", r.stdout)

    def test_missing_file_keeps_later_diagnostics(self):
        with tempfile.TemporaryDirectory() as root:
            later = os.path.join(root, "later.log")
            with open(later, "w") as f:
                f.write(self.LONG_FA)
            r = run("", os.path.join(root, "missing.log"), later)
            self.assertEqual(r.returncode, 1)
            self.assertIn("missing.log", r.stdout)
            self.assertIn("FLASH_ATTN_EXT", r.stdout)

    def test_response_budget_requires_measurement_on_each_device(self):
        zero = self.RESOURCE.format(response=0, requests=0, pending=0)
        ok = self.RESOURCE.format(response=1, requests=1, pending=0)
        for extra in ("", zero, ok.replace("HTP0", "HTP1:0"), ok + "HTP0 profile-resource truncated\n"):
            with self.subTest(extra=extra):
                r = run(self.LONG_FA + extra, "--fail", "--response-budget-ms", "25")
                self.assertEqual(r.returncode, 1, r.stdout)
                self.assertIn("!!", r.stdout)
        for limit in ("nan", "inf", "0", "-1"):
            self.assertEqual(run(self.LONG_FA + ok, "--response-budget-ms", limit).returncode, 2)

    def test_sums_yields_per_group(self):
        text = MM.format(usec=900, tail=" yields 2") + MM.format(usec=800, tail=" yields 1") + \
            FA.format(usec=500, tail=" yields 0")
        r = run(text, "--fail", "--min-yields", "MUL_MAT:hmx-tiled=3", "--min-yields", "MUL_MAT=1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("3 yields inside ops", r.stdout)
        self.assertIn("ok: 3 yields inside MUL_MAT:hmx-tiled", r.stdout)
        mm_row = [line for line in r.stdout.splitlines() if " MUL_MAT " in line][0]
        self.assertEqual(mm_row.split()[4], "3")  # max, p95, mean, count, yields

    def test_yields_after_pmu(self):
        r = run(MM.format(usec=900, tail=" pmu [1,2,3,4,5,6,7,8] yields 4"), "--fail", "--min-yields", "MUL_MAT=4")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_missing_yields_fail(self):
        text = MM.format(usec=900, tail=" yields 0") + FA.format(usec=500, tail=" yields 5")
        r = run(text, "--fail", "--min-yields", "MUL_MAT=1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("MISSING: 0 yields inside MUL_MAT", r.stdout)
        # without --fail the shortfall is only reported
        self.assertEqual(run(text, "--min-yields", "MUL_MAT=1").returncode, 0)

    def test_old_log_without_yields(self):
        text = MM.format(usec=900, tail="")
        r = run(text, "--fail")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("not reported by this build", r.stdout)
        self.assertEqual([line for line in r.stdout.splitlines() if " MUL_MAT " in line][0].split()[4], "-")
        # an expectation cannot be met by a log that does not report yields
        self.assertEqual(run(text, "--fail", "--min-yields", "MUL_MAT=1").returncode, 1)

    def test_exempt(self):
        text = MM.format(usec=90000, tail=" yields 0")
        self.assertEqual(run(text, "--fail", "--yielding", "").returncode, 1)
        r = run(text, "--fail", "--yielding", "", "--exempt", r"MUL_MAT:hmx-tiled=^1024:3584\sx\s1024:512\s")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("1 group(s) over the budget", r.stdout)
        self.assertTrue([l for l in r.stdout.splitlines() if l.startswith("xx")], r.stdout)
        # another tag or shape does not match
        self.assertEqual(run(text, "--fail", "--yielding", "", "--exempt", "MUL_MAT:hvx-tiled=.").returncode, 1)
        self.assertEqual(run(text, "--fail", "--yielding", "", "--exempt", "MUL_MAT=^2048:").returncode, 1)
        self.assertEqual(run(text, "--exempt", "MUL_MAT").returncode, 2)
        self.assertEqual(run(text, "--exempt", "MUL_MAT=(").returncode, 2)

    def test_bad_spec(self):
        self.assertEqual(run(MM.format(usec=1, tail=""), "--min-yields", "MUL_MAT").returncode, 2)


if __name__ == "__main__":
    unittest.main()
