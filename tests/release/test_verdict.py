#!/usr/bin/env python3
"""Offline tests of scripts/verdict.py on synthetic target results (no device needed).

  python3 -m unittest discover -s tests/release -v
"""

import contextlib
import io
import math
import os
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import verdict  # noqa: E402

PASS, FAIL, REVIEW = 0, 1, 3

KNOWN = "SUB type=f16 1e-6 f16 rounding\nPOOL_2D k0=128,.*p0=(64|128), any padding\n"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(textwrap.dedent(text).lstrip("\n"))


def compare_summary(two=True, drop_line=None, edit=None):
    lines = ["new: build abc", "old: build def" if two else "old: "]
    versions = ["old", "new"] if two else ["new"]
    lines.append("## leak 2026-11-04T00:00:00Z")
    lines.append("leak rc=0 OK")
    lines.append("## llm 2026-11-04T00:00:00Z")
    for v in versions:
        for m in ("Q3", "Q35"):
            lines.append(f"llm {v} {m} rc=0 md5=aaaa {'same' if v == 'new' and two else ''} 12 ms per token")
    lines.append("## bench 2026-11-04T00:00:00Z")
    for v in versions:
        for m in ("Q3", "Q35"):
            lines.append(f"bench {v} {m} rc=0 pp512 1000.0  tg128 50.0  ")
    # mtp and lora run old, new, new, old with an old package (compare-packages.sh abba)
    abba = ["old", "new", "new", "old"] if two else ["new"]
    lines.append("## mtp 2026-11-04T00:00:00Z")
    for v in abba:
        lines.append(f"bench {v} G4 rc=0 tg128 30.00 prompt=664 md5=ffff {'same' if v == 'new' and two else ''}")
        lines.append(f"bench {v} G4MTP1 rc=0 tg128 35.00 prompt=664 accept=100/200 md5=ffff {'same' if v == 'new' and two else ''}")
    lines.append("## lora 2026-11-04T00:00:00Z")
    for v in abba:
        lines.append(f"bench {v} G4LORA rc=0 tg128 27.00 prompt=664 md5=eeee {'same' if v == 'new' and two else ''}")
    lines.append("## prefill 2026-11-04T00:00:00Z")
    lines += ["prefill fa=on rc=0 1000 ms", "prefill fa=off rc=0 2000 ms"]
    lines.append("## asr 2026-11-04T00:00:00Z")
    for v in versions:
        for d in ("HTP0", "HTP1"):
            for w in ("ja_second", "input"):
                lines.append(f"asr {v} {d} {w} rc=0 text=bbbb {'same' if v == 'new' and two else ''}")
    lines.append("asr new HTP0 l060 rc=0 text=cccc")
    lines.append("## sv 2026-11-04T00:00:00Z")
    for v in versions:
        for d in ("HTP0", "HTP1"):
            for n in ("input", "input30", "browser-captured", "short100"):
                lines.append(f"sv {v} {d} {n} rc=0 md5=dddd {'same' if v == 'new' and two else ''}")
    lines.append("## servers 2026-11-04T00:00:00Z")
    lines += ["servers ready rc=0", "sv soak rc=0 600 ok", "nemo soak rc=0 24 ok (RSS of NeMo is recorded, not gated)",
              "servers stopped after 1s alive="]
    if drop_line:
        lines = [l for l in lines if not l.startswith(drop_line)]
    if edit:
        lines = [edit(l) for l in lines]
    return "\n".join(lines) + "\n"


class VerdictTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        self.known = os.path.join(self.d, "known.txt")
        write(self.known, KNOWN)

    def tearDown(self):
        self.tmp.cleanup()

    def run_verdict(self, *args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            level = verdict.main(["--known", self.known, *args])
        self.output = buf.getvalue()
        return level

    # --ops

    OP_PROFILE = "ggml-hex: HTP0 profile-op {op}|a -> b|1:1 -> 1:1|f32 -> f32|x|usec {usec} cycles 1\n"

    def ops_dir(self, rows, ops=("ADD", "SUB"), logs=None, profile=True, mm_rows="mm-rows rc=0 PASS"):
        rows = [*rows, mm_rows] if mm_rows else rows
        d = os.path.join(self.d, "ops")
        write(os.path.join(d, "ops.txt"), "".join(o + "\n" for o in ops))
        write(os.path.join(d, "summary.txt"), "package: x\n" + "".join(r + "\n" for r in rows))
        logs = dict(logs or {})
        for op in ops:  # device-tests.sh --ops profiles every op
            body = textwrap.dedent(logs.get(op, "")).lstrip("\n")
            logs[op] = (self.OP_PROFILE.format(op=op, usec=100) if profile else "") + body
        for name, text in logs.items():
            write(os.path.join(d, f"test_{name}.log"), text)
        return d

    def test_ops_pass(self):
        d = self.ops_dir(["test ADD rc=0 10/10 tests passed", "test SUB rc=0 4/4 tests passed", "metadata rc=0 OK"])
        self.assertEqual(self.run_verdict("--ops", d), PASS, self.output)

    def test_ops_fwht_ops_need_the_run_without_fwht(self):
        case = "MUL_MAT(type_a=q8_0,type_b=f32,m=64,n=64,k=256,bs=[1,1])"
        log = f"[MUL_MAT] ERR = 0.002500000 > 0.000500000   {case}: FAIL\nFailing tests:\n  {case}\n"
        fail, ok = "rc=1 0/1 tests passed", "rc=0 1/1 tests passed"
        known = os.path.join(self.d, "known.txt")
        write(known, "MUL_MAT type_a=q8_0 4e-3 clipped test weights\n")
        for rows, expected in (((fail, ok), PASS), ((ok, None), FAIL), ((fail, None), FAIL), ((ok, fail), FAIL)):
            names = [n for n, r in zip(("MUL_MAT", "MUL_MAT_FWHT0"), rows) if r]
            d = self.ops_dir([f"test {n} {r}" for n, r in zip(names, rows)], ops=names,
                             logs={n: log for n, r in zip(names, rows) if r == fail})
            self.assertEqual(self.run_verdict("--ops", d, "--known", known), expected, self.output)
        self.assertIn("MUL_MAT_FWHT0: MUL_MAT(", self.output)

    def test_failing_cases_takes_the_worst_of_several_nodes(self):
        log = os.path.join(self.d, "nodes.log")
        for text, expected in (
                ("[MUL_MAT] ERR = 0.002000000 > 0.000500000", 0.002),
                ("[MUL_MAT] ERR = 0.002000000 > 0.000500000   [ADD] ERR = 0.030000000 > 0.000500000", 0.03),
                ("[MUL_MAT] ERR = 0.002000000 > 0.000500000   [ADD] NaN at index 3 (HTP0=nan CPU=1.0)", math.inf),
                ("[MUL_MAT] ERR = 0.002000000 > 0.000500000 tensor byte mismatch: sentinel_1", math.inf)):
            for op in ("MUL_MAT_FUSION", "ggml_internal_op"):
                write(log, f"{text}   {op}(type=q8_0,m=8): FAIL\nFailing tests:\n  {op}(type=q8_0,m=8)\n")
                self.assertEqual(verdict.failing_cases(log), ([f"{op}(type=q8_0,m=8)"], {f"{op}(type=q8_0,m=8)": expected}))

    def test_ops_no_supported_cases_requires_matching_inventory(self):
        log = "0/0 tests passed\nno test case ran: the selected test cases are not supported\n"
        d = self.ops_dir(["test ADD rc=1 0/0 tests passed"], ops=("ADD",), logs={"ADD": log})
        support = os.path.join(d, "support.log")
        write(support, "inventory\n  ADD(type=f32): NOT SUPPORTED\n")
        self.assertEqual(self.run_verdict("--ops", d), PASS, self.output)
        write(support, "inventory\n  ADD(type=f32): SUPPORTED\n")
        self.assertEqual(self.run_verdict("--ops", d), FAIL, self.output)
        os.remove(support)
        self.assertEqual(self.run_verdict("--ops", d), FAIL, self.output)
        write(support, "inventory\n  ADD(type=f32): NOT SUPPORTED\n")
        write(os.path.join(d, "test_ADD.log"), "0/0 tests passed\n")
        self.assertEqual(self.run_verdict("--ops", d), FAIL, self.output)

    def test_ops_known_failure(self):
        log = """
        [SUB] ERR = 0.0000005 > 0.0000001   SUB(type=f16,ne=[1,1,1,1]): FAIL
        Failing tests:
          SUB(type=f16,ne=[1,1,1,1])
        """
        d = self.ops_dir(["test ADD rc=0 10/10 tests passed", "test SUB rc=1 3/4 tests passed"], logs={"SUB": log})
        self.assertEqual(self.run_verdict("--ops", d), PASS, self.output)

    def test_ops_unknown_failure(self):
        log = """
        [ADD] ERR = 0.5 > 0.0000001   ADD(type=f32,ne=[1,1,1,1]): FAIL
        Failing tests:
          ADD(type=f32,ne=[1,1,1,1])
        """
        d = self.ops_dir(["test ADD rc=1 9/10 tests passed", "test SUB rc=0 4/4 tests passed"], logs={"ADD": log})
        self.assertEqual(self.run_verdict("--ops", d), FAIL, self.output)

    def test_ops_empty_support_list(self):
        d = self.ops_dir([], ops=())
        self.assertEqual(self.run_verdict("--ops", d), FAIL, self.output)

    def test_ops_missing_op(self):
        d = self.ops_dir(["test ADD rc=0 10/10 tests passed"])
        self.assertEqual(self.run_verdict("--ops", d), FAIL, self.output)
        self.assertIn("1 of 2 supported ops have no result", self.output)

    def test_ops_signal_and_not_runnable(self):
        for rc in ("-11", "127", "124"):
            d = self.ops_dir([f"test ADD rc={rc} ", "test SUB rc=0 4/4 tests passed"])
            self.assertEqual(self.run_verdict("--ops", d), FAIL, rc)

    def test_ops_rc0_without_count(self):
        d = self.ops_dir(["test ADD rc=0 ", "test SUB rc=0 4/4 tests passed"])
        self.assertEqual(self.run_verdict("--ops", d), FAIL, self.output)

    def test_ops_duplicate_rows(self):
        d = self.ops_dir(["test ADD rc=0 10/10 tests passed", "test ADD rc=0 10/10 tests passed",
                          "test SUB rc=0 4/4 tests passed"])
        self.assertEqual(self.run_verdict("--ops", d), FAIL, self.output)

    def test_ops_mm_rows(self):
        rows = ["test ADD rc=0 10/10 tests passed", "test SUB rc=0 4/4 tests passed"]
        for mm_rows, want in (("mm-rows rc=0 PASS", PASS), ("mm-rows rc=1 FAIL", FAIL), ("mm-rows rc=77 skipped", FAIL),
                              ("mm-rows rc=0 ", FAIL), ("mm-rows rc=0 PASS\nmm-rows rc=0 PASS", FAIL),
                              (None, FAIL)):
            self.assertEqual(self.run_verdict("--ops", self.ops_dir(rows, mm_rows=mm_rows)), want, self.output)
        self.assertIn("no mm-rows result", self.output)

    def test_ops_split_result(self):
        ops = ["test ADD rc=0 10/10 tests passed", "test SUB rc=0 4/4 tests passed"]
        names = ["split-state", "split-norm", "index-split", "profile", "repack"]
        full = [f"split {n} rc=0" for n in names]
        for split, want in ((full, PASS), ([], PASS), (full[:4] + ["split repack rc=1"], FAIL), (full[:1], FAIL),
                            (full[:1] * 5, FAIL), (full + full[:1], FAIL)):
            d = self.ops_dir(ops + split)
            self.assertEqual(self.run_verdict("--ops", d), want, self.output)

    def test_ops_metadata_fail(self):
        d = self.ops_dir(["test ADD rc=0 10/10 tests passed", "test SUB rc=0 4/4 tests passed", "metadata rc=1 grew"])
        self.assertEqual(self.run_verdict("--ops", d), FAIL, self.output)

    def test_ops_over_budget(self):
        rows = ["test ADD rc=0 10/10 tests passed", "test SUB rc=0 4/4 tests passed"]
        d = self.ops_dir(rows, logs={"ADD": self.OP_PROFILE.format(op="CONV_2D", usec=86000)})
        self.assertEqual(self.run_verdict("--ops", d, "--known-budget", os.devnull), FAIL, self.output)
        self.assertIn("over the op budget", self.output)

    def test_ops_yielding_over_budget(self):
        # an op that releases VTCM/HMX inside is left to the probe
        rows = ["test ADD rc=0 10/10 tests passed", "test SUB rc=0 4/4 tests passed"]
        d = self.ops_dir(rows, logs={"ADD": self.OP_PROFILE.format(op="SOFT_MAX", usec=86000)})
        self.assertEqual(self.run_verdict("--ops", d, "--known-budget", os.devnull), PASS, self.output)

    def test_ops_over_budget_known(self):
        rows = ["test ADD rc=0 10/10 tests passed", "test SUB rc=0 4/4 tests passed"]
        d = self.ops_dir(rows, logs={"ADD": self.OP_PROFILE.format(op="CONV_2D", usec=86000)})
        known = os.path.join(self.d, "budget.txt")
        write(known, "# comment\nCONV_2D ^1:1\s->\s1:1\s a reason\n")
        self.assertEqual(self.run_verdict("--ops", d, "--known-budget", known), PASS, self.output)
        write(known, "CONV_2D ^2:2 another shape\n")
        self.assertEqual(self.run_verdict("--ops", d, "--known-budget", known), FAIL, self.output)

    def test_ops_without_profile(self):
        d = self.ops_dir(["test ADD rc=0 10/10 tests passed", "test SUB rc=0 4/4 tests passed"], profile=False)
        self.assertEqual(self.run_verdict("--ops", d), FAIL, self.output)
        self.assertIn("no profile-op lines", self.output)

    # --long

    def long_dir(self, rows, logs):
        d = os.path.join(self.d, "long")
        write(os.path.join(d, "summary.txt"), "".join(r + "\n" for r in rows))
        for name, text in logs.items():
            write(os.path.join(d, f"long_{name}.log"), text)
        return d

    PROFILE = "ggml-hex: HTP0 profile-op {op}|a -> b|f32 -> f32|x|usec {usec} cycles 1\n2/2 backends passed\n"

    def test_long_pass_and_cpu(self):
        d = self.long_dir(["long fa rc=0", "long argsort rc=0"],
                          {"fa": self.PROFILE.format(op="FLASH_ATTN_EXT", usec=90000), "argsort": "2/2 backends passed\n"})
        self.assertEqual(self.run_verdict("--long", d), PASS, self.output)
        self.assertIn("left to the CPU", self.output)

    def test_long_unsupported_only_pass(self):
        log = "0/0 tests passed\nno test case ran: the selected test cases are not supported\n1/2 backends passed\nFAIL\n"
        d = self.long_dir(["long fa rc=0", "long argsort rc=1"],
                          {"fa": self.PROFILE.format(op="FLASH_ATTN_EXT", usec=90000), "argsort": log})
        self.assertEqual(self.run_verdict("--long", d), PASS, self.output)
        self.assertIn("left to the CPU", self.output)

    def test_long_rc1_with_failing_tests_fails(self):
        log = "0/0 tests passed\nFailing tests:\n  ARGSORT(type=f32)\n1/2 backends passed\nFAIL\n"
        d = self.long_dir(["long argsort rc=1"], {"argsort": log})
        self.assertEqual(self.run_verdict("--long", d), FAIL, self.output)

    def test_long_rc1_without_unsupported_msg_fails(self):
        log = "0/0 tests passed\n1/2 backends passed\nFAIL\n"
        d = self.long_dir(["long argsort rc=1"], {"argsort": log})
        self.assertEqual(self.run_verdict("--long", d), FAIL, self.output)

    def test_long_over_budget(self):
        d = self.long_dir(["long lu rc=0"], {"lu": self.PROFILE.format(op="LIGHTNING_INDEXER", usec=90000)})
        self.assertEqual(self.run_verdict("--long", d), FAIL, self.output)

    def test_long_crashed(self):
        d = self.long_dir(["long fa rc=139"], {"fa": "Segmentation fault\n"})
        self.assertEqual(self.run_verdict("--long", d), FAIL, self.output)

    def test_long_empty(self):
        d = self.long_dir([], {})
        self.assertEqual(self.run_verdict("--long", d), FAIL, self.output)

    # --compare

    def compare(self, text):
        p = os.path.join(self.d, "summary.txt")
        write(p, text)
        return self.run_verdict("--compare", p)

    def test_compare_pass(self):
        self.assertEqual(self.compare(compare_summary()), PASS, self.output)

    def vlm_summary(self, logs):
        text = compare_summary() + "## vlm 2026-11-20T00:00:00Z\nvlm new HTP1 rc=0 md5=eeee\nvlm new HTP0 rc=0 md5=eeee\n"
        for name, body in logs.items():
            write(os.path.join(self.d, f"vlm_new_{name}.err"), body)
        return text

    def test_compare_vlm(self):
        logs = {d: self.OP_PROFILE.format(op="UPSCALE", usec=8000) for d in ("HTP0", "HTP1")}
        self.assertEqual(self.compare(self.vlm_summary(logs)), PASS, self.output)

    def test_compare_vlm_over_budget(self):
        logs = {"HTP0": self.OP_PROFILE.format(op="UPSCALE", usec=8000),
                "HTP1": self.OP_PROFILE.format(op="CONV_2D", usec=86000)}
        self.assertEqual(self.compare(self.vlm_summary(logs)), FAIL, self.output)
        self.assertIn("compare: vlm: over the op budget", self.output)

    def test_compare_vlm_without_logs(self):
        self.assertEqual(self.compare(self.vlm_summary({})), FAIL, self.output)

    def test_compare_vlm_interrupted(self):
        text = self.vlm_summary({"HTP1": self.OP_PROFILE.format(op="UPSCALE", usec=8000)})
        text = text.replace("vlm new HTP0 rc=0 md5=eeee\n", "")
        self.assertEqual(self.compare(text), FAIL, self.output)

    def test_compare_new_only(self):
        self.assertEqual(self.compare(compare_summary(two=False)), PASS, self.output)

    def test_compare_abba_means(self):
        # one slow server process each way (-3.3% alone) is within the limit as a mean of two
        speeds = {"old": iter(["30.00", "29.00"]), "new": iter(["29.00", "29.80"])}
        def edit(l):
            for v in ("old", "new"):
                if l.startswith(f"bench {v} G4 rc=0 tg128 30.00"):
                    return l.replace("tg128 30.00", "tg128 " + next(speeds[v]))
            return l
        self.assertEqual(self.compare(compare_summary(edit=edit)), PASS, self.output)
        self.assertIn("bench G4 tg128 29.5 -> 29.4 (-0.3%) (means of 2/2)", self.output)

    def test_compare_abba_drop_fails(self):
        s = compare_summary(edit=lambda l: l.replace("bench new G4LORA rc=0 tg128 27.00", "bench new G4LORA rc=0 tg128 26.00"))
        self.assertEqual(self.compare(s), FAIL, self.output)
        self.assertIn("bench G4LORA tg128 27 -> 26 (-3.7%) (means of 2/2)", self.output)

    def test_compare_abba_interrupted(self):
        lines = compare_summary().splitlines(keepends=True)
        last_old = max(i for i, l in enumerate(lines) if l.startswith("bench old G4LORA "))
        del lines[last_old]
        self.assertEqual(self.compare("".join(lines)), FAIL, self.output)
        self.assertIn("compare: step lora has 3 of 4 result lines", self.output)

    def test_compare_rc127_old(self):
        s = compare_summary(edit=lambda l: l.replace("llm old Q3 rc=0", "llm old Q3 rc=127"))
        self.assertEqual(self.compare(s), FAIL, self.output)

    def test_compare_signal(self):
        s = compare_summary(edit=lambda l: l.replace("prefill fa=off rc=0", "prefill fa=off rc=-6"))
        self.assertEqual(self.compare(s), FAIL, self.output)

    def test_compare_different_is_review(self):
        s = compare_summary(edit=lambda l: l.replace("sv new HTP1 input rc=0 md5=dddd same", "sv new HTP1 input rc=0 md5=eeee DIFFERENT"))
        self.assertEqual(self.compare(s), REVIEW, self.output)

    def test_compare_review_accepted(self):
        s = compare_summary(edit=lambda l: l.replace("asr new HTP1 input rc=0 text=bbbb same", "asr new HTP1 input rc=0 text=eeee DIFFERENT"))
        acc = os.path.join(self.d, "accept.txt")
        write(acc, "# reviewed\nasr.new.HTP1.input new text equals the CPU reference\nnever.matches unused\n")
        self.assertEqual(self.compare_with(s, "--accept", acc), PASS, self.output)
        self.assertIn("accept  compare: asr new HTP1 input", self.output)
        self.assertIn("matched nothing", self.output)

    def test_compare_fail_not_accepted(self):
        s = compare_summary(edit=lambda l: l.replace("llm old Q3 rc=0", "llm old Q3 rc=127"))
        acc = os.path.join(self.d, "accept.txt")
        write(acc, "llm accept everything\n")
        self.assertEqual(self.compare_with(s, "--accept", acc), FAIL, self.output)

    def compare_with(self, text, *args):
        p = os.path.join(self.d, "summary.txt")
        write(p, text)
        return self.run_verdict("--compare", p, *args)

    def test_compare_interrupted_step(self):
        self.assertEqual(self.compare(compare_summary(drop_line="sv new HTP1")), FAIL, self.output)
        self.assertIn("step sv has", self.output)

    def test_compare_server_alive(self):
        s = compare_summary(edit=lambda l: l.replace("alive=", "alive=nemo"))
        self.assertEqual(self.compare(s), FAIL, self.output)

    def test_compare_speed_drop(self):
        s = compare_summary(edit=lambda l: l.replace("bench new Q35 rc=0 pp512 1000.0", "bench new Q35 rc=0 pp512 960.0"))
        self.assertEqual(self.compare(s), FAIL, self.output)

    def test_compare_speed_abba_means(self):
        # old/new/new/old: old 1000 and 980, new 990 and 985 -> -0.25%, within 3%
        s = compare_summary()
        s += "## bench 2026-11-04T01:00:00Z\n"
        s = s.replace("## bench 2026-11-04T01:00:00Z\n", "")
        s = s.replace("bench old Q35 rc=0 pp512 1000.0  tg128 50.0  \n",
                      "bench old Q35 rc=0 pp512 1000.0  tg128 50.0  \nbench old Q35 rc=0 pp512 980.0  tg128 50.0  \n")
        s = s.replace("bench new Q35 rc=0 pp512 1000.0  tg128 50.0  \n",
                      "bench new Q35 rc=0 pp512 990.0  tg128 50.0  \nbench new Q35 rc=0 pp512 985.0  tg128 50.0  \n")
        self.assertEqual(self.compare(s), PASS, self.output)
        self.assertIn("means of 2/2", self.output)

    def test_compare_bench_without_values(self):
        s = compare_summary(edit=lambda l: "bench new Q3 rc=0 " if l.startswith("bench new Q3 ") else l)
        self.assertEqual(self.compare(s), FAIL, self.output)

    def test_compare_duplicate_step(self):
        s = compare_summary() + "## leak 2026-11-04T02:00:00Z\nleak rc=0 OK\n"
        self.assertEqual(self.compare(s), FAIL, self.output)

    def test_compare_empty(self):
        self.assertEqual(self.compare("new: x\n"), FAIL, self.output)

    # --probe-dir

    def probe(self, name, lat, log=None):
        p = os.path.join(self.d, "probe", name + ".csv")
        write(p, "t_us,lat_us\n" + "".join(f"{i * 50000},{v}\n" for i, v in enumerate(lat)))
        if log is not None:
            write(p + ".log", log)
        return os.path.dirname(p)

    LOG = "dom=cdsp\nlat_us min 9 p50 17 p90 600 p99 8000 max {mx} | >5ms 2 >50ms 0 failed {failed}\n"

    def test_contention(self):
        path = os.path.join(self.d, "contention.log")
        op = self.OP_PROFILE.format(op="FLASH_ATTN_EXT", usec=80000)
        self.assertEqual(self.run_verdict("--contention", path), FAIL, self.output)
        self.assertIn(path, self.output)
        write(path, "HTP0 profile-resource broken\n" + op)
        self.assertEqual(self.run_verdict("--contention", path), FAIL, self.output)
        self.assertIn("malformed profile-resource", self.output)
        self.assertNotIn("no profile-op", self.output)
        record = ("ggml-hex: HTP0 profile-resource session response-max-us 26000 requests 1 "
                  "pending-us 0 hold-max-us 80000 releases 1\n")
        write(path, op + record)
        self.assertEqual(self.run_verdict("--contention", path), FAIL, self.output)
        self.assertIn("response-max-us 26000", self.output)
        self.assertEqual(self.run_verdict("--contention", path, "--probe-ms", "27"), PASS, self.output)
        write(path, op)
        self.assertEqual(self.run_verdict("--contention", path), FAIL, self.output)
        self.assertIn("unmeasured", self.output)

    def test_probe_pass(self):
        d = self.probe("asr_0", [10, 200, 12000], self.LOG.format(mx=12000, failed=0))
        self.probe("asr_1", [10, 20])
        self.assertEqual(self.run_verdict("--probe-dir", d), PASS, self.output)

    def test_probe_over_limit(self):
        d = self.probe("asr_0", [10, 26000])
        self.assertEqual(self.run_verdict("--probe-dir", d), FAIL, self.output)

    def test_probe_failed_sample(self):
        d = self.probe("asr_0", [10, -1])
        self.assertEqual(self.run_verdict("--probe-dir", d), FAIL, self.output)

    def test_probe_log_reports_failure(self):
        d = self.probe("asr_0", [10, 20], self.LOG.format(mx=20, failed=3))
        self.assertEqual(self.run_verdict("--probe-dir", d), FAIL, self.output)

    def test_probe_empty_csv(self):
        d = self.probe("asr_0", [])
        self.assertEqual(self.run_verdict("--probe-dir", d), FAIL, self.output)

    def test_probe_no_csv(self):
        os.makedirs(os.path.join(self.d, "none"))
        self.assertEqual(self.run_verdict("--probe-dir", os.path.join(self.d, "none")), FAIL, self.output)

    def test_probe_ignores_other_csv(self):
        d = self.probe("asr_0", [10, 20])
        write(os.path.join(d, "soak_sv.csv"), "request,rss_kib\n1,100\n")
        self.assertEqual(self.run_verdict("--probe-dir", d), PASS, self.output)

    # general

    def test_nothing_to_check(self):
        self.assertEqual(self.run_verdict(), FAIL)

    def test_json(self):
        d = self.ops_dir(["test ADD rc=0 10/10 tests passed", "test SUB rc=0 4/4 tests passed"])
        j = os.path.join(self.d, "v.json")
        self.run_verdict("--ops", d, "--json", j)
        import json
        with open(j) as f:
            data = json.load(f)
        self.assertEqual(data["verdict"], "PASS")
        self.assertTrue(any(f["check"] == "ops" for f in data["findings"]))


if __name__ == "__main__":
    unittest.main()
