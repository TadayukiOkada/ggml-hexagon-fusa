#!/usr/bin/env python3
"""PASS / REVIEW / FAIL for the target test runs of an upstream import.

  --ops DIR       device-tests.sh --ops --rows output. Every op listed by the support run (ops.txt) must
                  have exactly one result row with a pass count; every failing case must match
                  tests/known-failures.txt (op, case regex, largest error); an op that fails without
                  a list of failing cases (crash, timeout, signal) fails. The --rows result
                  (test-hexagon-mm-rows) must be there and pass; --leak and --split in the same summary
                  must pass. An empty or partial summary fails. The op times of test_*.log
                  (GGML_HEXAGON_PROFILE) must stay within the op budget (scripts/op-budget.py --fail),
                  except the groups in tests/known-over-budget.txt (--known-budget).
  --long DIR      device-tests.sh --long output: every long step rc=0 with a log that has profile
                  lines, then scripts/op-budget.py --fail on long_*.log (no op over the budget that
                  does not yield inside).
  --compare F     compare-packages.sh summary.txt. Each "## step" must have all its result lines
                  (counts below), each with rc=0; a server left running fails; llama-bench new below
                  old by more than --speed-drop fails (the means when a pair was run several times,
                  e.g. old/new/new/old); an output that differs from the old package's is REVIEW.
                  The vlm step's profiles (vlm_new_*.err next to the summary) must stay within the
                  op budget (scripts/op-budget.py --fail).
  --probe-dir D   tools/vtcmlat CSVs (header t_us,lat_us) under D: every CSV must have samples,
                  no failed (negative) sample and a maximum below --probe-ms (the FuSa self-test
                  stops the DSP at 50 ms); its .log, when present, must report no failure. No CSV
                  at all fails.
  --probe F       older summary lines "probe <name> <n> samples, max=<us> us, timeouts=<n>".
  --contention F  profile log of a contention run. Require served requests and check response and
                  pending age against --probe-ms as well as the ordinary op budget.
  --accept F      reviewed differences: lines "<regex> <reason>"; a REVIEW finding that a regex
                  matches becomes "accepted" (printed with the reason). Only for decisions a reviewer
                  recorded for this release; a FAIL is never accepted. Unused lines are reported.
  --json OUT      also write the findings as JSON (level, findings with kind/check/message).

Exit 0 PASS, 3 REVIEW, 1 FAIL. Prints one line per finding.

usage: scripts/verdict.py [--ops DIR] [--long DIR] [--compare F]... [--probe-dir D]... [--probe F]...
                          [--known tests/known-failures.txt] [--known-budget tests/known-over-budget.txt]
                          [--speed-drop 0.03] [--probe-ms 25] [--contention F]...
                          [--json OUT]
"""

import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RC = re.compile(r"\brc=(-?\d+)\b")

# device-tests.sh --split
SPLIT_TESTS = ("split-state", "split-norm", "index-split", "profile", "repack")

# Result lines of one compare-packages.sh step, per package version run (old and new, or new
# only), plus lines for the new package only.
COMPARE_LINES = {
    "leak":    (0, 1),
    "llm":     (2, 0),
    "bench":   (2, 0),
    "bench-abba": (4, 0),
    "mtp":     (2, 0),
    "lora":    (1, 0),
    "prefill": (0, 2),
    "asr":     (4, 1),
    "sv":      (8, 0),
    "servers": (0, 4),
    "asr300":  (0, 1),
    "vlm":     (0, 2),
    "ap-parity": (0, 1),
}
# Steps that compare-packages.sh runs in the order old, new, new, old when there is an old package:
# twice the lines per version.
COMPARE_ABBA = {"mtp", "lora"}

# known-failures.txt allows these a larger error with the default GGML_HEXAGON_MM_FWHT=1, so their run without
# FWHT (device-tests.sh: <op>_FWHT0) has to be there.
FWHT_OPS = ("MUL_MAT", "MUL_MAT_ID", "MUL_MAT_GLU", "MUL_MAT_ADD_RESIDUAL", "NORM_MUL_MAT", "MUL_MAT_FUSION", "MUL_MAT_ADD",
            "MUL_MAT_ID_SHARED", "MUL_MAT_EPILOGUE", "MUL_MAT_GROUP")


def read_lines(path, errors="replace"):
    with open(path, errors=errors) as f:
        yield from f


def load_known(path):
    known = []
    for line in read_lines(path, errors="strict"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        op, pattern, limit, reason = line.split(None, 3)
        known.append({"op": op, "re": re.compile(pattern), "limit": None if limit == "any" else float(limit),
                      "reason": reason, "hits": 0})
    return known


def failing_cases(log):
    """(listed failing cases or None, {case: error}); the largest error of a case that checks several nodes,
    inf when any of them has a mismatch without a number (NaN, sentinel bytes)."""
    text = ANSI.sub("", Path(log).read_text(errors="replace"))
    errs = {}
    for m in re.finditer(r"^\[[A-Za-z0-9_]+\] (.*?)\s+([A-Za-z0-9_]+\(.*\)): FAIL$", text, re.M):
        nodes = re.split(r"\s+\[[A-Za-z0-9_]+\] ", m.group(1))
        es = [re.fullmatch(r"ERR = ([0-9.eE+-]+) > [0-9.eE+-]+", n.strip()) for n in nodes]
        errs[m.group(2)] = max(float(e.group(1)) if e else math.inf for e in es)
    listed = None
    if "Failing tests:" in text:
        tail = text.split("Failing tests:", 1)[1]
        listed = [l.strip() for l in tail.splitlines() if re.match(r"^  [A-Za-z0-9_]+\(", l)]
    return listed, errs


def rc_of(line):
    m = RC.search(line)
    return int(m.group(1)) if m else None


def unsupported_only(d, op, row):
    """Recognize the upstream no-supported-cases exit, never a missing or partial run."""
    if rc_of(row) != 1 or not re.search(r"\b0/0 tests passed\b", row):
        return False
    try:
        with open(os.path.join(d, "support.log"), errors="replace") as f:
            support = ANSI.sub("", f.read())
        with open(os.path.join(d, f"test_{op}.log"), errors="replace") as f:
            log = ANSI.sub("", f.read())
    except OSError:
        return False
    cases = re.findall(r"^\s+" + re.escape(op) + r"\(.*\): (NOT SUPPORTED|SUPPORTED)\s*$", support, re.M)
    return (bool(cases) and all(c == "NOT SUPPORTED" for c in cases)
            and "no test case ran: the selected test cases are not supported" in log
            and re.search(r"^\s*0/0 tests passed\s*$", log, re.M) is not None
            and "Failing tests:" not in log)


def _match_known_failures(listed, errs, known, out, prefix, op=None):
    matched = 0
    for case in listed:
        err = errs.get(case, math.inf)
        case_op = op or case.split("(", 1)[0]
        k = next((k for k in known if k["op"] == case_op and k["re"].search(case)
                  and (k["limit"] is None or err <= k["limit"])), None)
        if k:
            k["hits"] += 1
            matched += 1
        else:
            name = f"{op}: {case}" if op and op != case.split("(", 1)[0] else case
            out.fail(f"{prefix}: {name} ERR {err:g} not in the known failures")
    return matched


def check_ops(d, known, out, known_budget=()):
    summary = os.path.join(d, "summary.txt")
    if not os.path.isfile(summary):
        out.fail(f"ops: no {summary}")
        return
    rows = [l.rstrip("\n") for l in read_lines(summary) if l.startswith(("test ", "metadata ", "mm-rows ", "split "))]
    ops_txt = os.path.join(d, "ops.txt")
    expected = [l.strip() for l in read_lines(ops_txt)] if os.path.isfile(ops_txt) else []
    expected = [o for o in expected if o]
    if not expected:
        out.fail(f"ops: no supported ops listed in {ops_txt} (support run failed?)")
    mm_rows = [row for row in rows if row.startswith("mm-rows ")]
    if not mm_rows:
        out.fail("ops: no mm-rows result (device-tests.sh --rows)")
    elif len(mm_rows) > 1:
        out.fail(f"ops: {len(mm_rows)} mm-rows results (mixed runs in one directory?)")
    split = [row.split()[1] for row in rows if row.startswith("split ")]
    if split and sorted(split) != sorted(SPLIT_TESTS):
        out.fail(f"ops: graph-split results {' '.join(split)}, expected {' '.join(SPLIT_TESTS)} once each")
    seen = {}
    for row in rows:
        if row.startswith(("metadata ", "mm-rows ", "split ")):
            if rc_of(row) != 0 or (row.startswith("mm-rows ") and not re.search(r"\bPASS\b", row)):
                out.fail(f"ops: {row.strip()}")
            continue
        op = row.split()[1]
        seen[op] = seen.get(op, 0) + 1
        rc = rc_of(row)
        if rc is None:
            out.fail(f"ops: {op} without rc: {row}")
            continue
        if rc == 0:
            if not re.search(r"\b\d+/\d+ tests passed", row):
                out.fail(f"ops: {op} rc=0 without a pass count (did the test run?): {row}")
            continue
        if rc < 0 or rc > 128 or rc in (124, 126, 127):
            out.fail(f"ops: {op} rc={rc} (signal, timeout or not runnable)")
            continue
        if unsupported_only(d, op, row):
            out.note(f"ops: {op} has no supported cases (support inventory and test agree)")
            continue
        listed, errs = failing_cases(os.path.join(d, f"test_{op}.log"))
        if not listed:
            out.fail(f"ops: {op} rc={rc} without a list of failing cases (crash or timeout)")
            continue
        _match_known_failures(listed, errs, known, out, "ops", op=op)
    for op, n in sorted(seen.items()):
        if n > 1:
            out.fail(f"ops: {op} has {n} result rows (mixed runs in one directory?)")
    for op in FWHT_OPS:
        if op in seen and f"{op}_FWHT0" not in seen:
            out.fail(f"ops: {op} without its {op}_FWHT0 run")
    missing = [o for o in expected if o not in seen]
    if missing:
        out.fail(f"ops: {len(missing)} of {len(expected)} supported ops have no result: {' '.join(missing[:10])}")
    extra = [o for o in seen if expected and o not in expected]
    if extra:
        out.fail(f"ops: results for ops the support run did not list: {' '.join(extra[:10])}")
    for k in known:
        if k["hits"]:
            out.note(f"ops: known {k['op']} {k['re'].pattern}: {k['hits']} case(s) ({k['reason']})")
        elif k["op"] in seen:
            out.note(f"ops: known {k['op']} {k['re'].pattern} no longer fails: remove it from the list?")
    out.note(f"ops: {len(seen)} ops checked")
    check_budget(sorted(glob.glob(os.path.join(d, "test_*.log"))), "ops", out, known_budget)


def read_known_budget(path):
    """tests/known-over-budget.txt: <OP or OP:tag> <regex> <reason> -> op-budget.py --exempt specs"""
    specs = []
    if path and os.path.isfile(path):
        for line in read_lines(path):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 2)
            if len(parts) < 3:
                raise SystemExit(f"verdict: {path}: expected '<op> <regex> <reason>': {line}")
            specs.append(f"{parts[0]}={parts[1]}")
    return specs


def check_budget(logs, what, out, exempt=(), response_ms=None):
    """scripts/op-budget.py --fail on profile logs; no profile lines fails"""
    if not logs:
        out.fail(f"{what}: no logs for the op budget")
        return
    args = [a for e in exempt for a in ("--exempt", e)]
    if response_ms is not None:
        args.extend(["--response-budget-ms", str(response_ms)])
    r = subprocess.run([sys.executable, os.path.join(HERE, "op-budget.py"), "--fail", "--top", "0", *args, *logs],
                       capture_output=True, text=True)
    if r.returncode == 2:
        out.fail(f"{what}: no profile-op lines in {len(logs)} logs (run with GGML_HEXAGON_PROFILE=1)")
        return
    if r.returncode:
        if not r.stdout.strip() and r.stderr.strip():
            out.fail(f"{what}: {r.stderr.strip().splitlines()[-1]}")
        for line in r.stdout.splitlines():
            if line.startswith("!!"):
                reason = "budget check" if response_ms is not None else "over the op budget"
                out.fail(f"{what}: {reason}: {' '.join(line[2:].split())}")
    (out.fail if r.returncode else out.note)(f"{what}: op-budget.py --fail rc={r.returncode} on {len(logs)} logs")


def long_unsupported_only(text):
    """Recognize the upstream no-supported-cases exit in a --long log (0/0 tests passed)."""
    return ("no test case ran: the selected test cases are not supported" in text
            and re.search(r"^\s*0/0 tests passed\s*$", text, re.M) is not None
            and "backends passed" in text
            and "Failing tests:" not in text
            and "profile-op" not in text)


def check_long(d, out, known=()):
    summary = os.path.join(d, "summary.txt")
    steps = [l for l in read_lines(summary) if l.startswith("long ")] if os.path.isfile(summary) else []
    if not steps:
        out.fail(f"long: no long results in {summary}")
    for line in steps:
        name, rc = line.split()[1], rc_of(line)
        log = os.path.join(d, f"long_{name}.log")
        text = ANSI.sub("", Path(log).read_text(errors="replace")) if os.path.isfile(log) else ""
        if rc == 1 and long_unsupported_only(text):
            out.note(f"long: {name}: no op ran on the HTP (left to the CPU by the op budget)")
            continue
        if rc is None or rc < 0 or rc > 128 or rc in (124, 126, 127):
            out.fail(f"long: {line.strip()}")
        elif rc != 0:
            if not os.path.isfile(log):
                out.fail(f"long: {line.strip()} (missing {log})")
                continue
            listed, errs = failing_cases(log)
            if not listed:
                out.fail(f"long: {line.strip()}")
            else:
                matched = _match_known_failures(listed, errs, known, out, f"long {name}")
                if matched == len(listed):
                    out.note(f"long: {name}: {matched} known failure(s)")
        if "backends passed" not in text:
            out.fail(f"long: {name}: {log} has no test result")
        elif "profile-op" not in text:
            out.note(f"long: {name}: no op ran on the HTP (left to the CPU by the op budget)")
    for k in known:
        if k["hits"]:
            out.note(f"long: known {k['op']} {k['re'].pattern}: {k['hits']} case(s) ({k['reason']})")
    logs = sorted(glob.glob(os.path.join(d, "long_*.log")))
    if not logs:
        out.fail(f"long: no long_*.log in {d}")
        return
    r = subprocess.run([sys.executable, os.path.join(HERE, "op-budget.py"), "--fail", *logs],
                       capture_output=True, text=True)
    (out.fail if r.returncode else out.note)(f"long: op-budget.py --fail rc={r.returncode} on {len(logs)} logs")


def check_compare(path, drop, out):
    if not os.path.isfile(path):
        out.fail(f"compare: no {path}")
        return
    lines = [l.rstrip("\n") for l in read_lines(path)]
    two = any(re.match(r"old: \S", l) for l in lines)
    steps = {}
    cur = None
    bench = {}
    for line in lines:
        s = line.strip()
        m = re.match(r"## (\S+)", s)
        if m:
            cur = m.group(1)
            if cur in steps:
                out.fail(f"compare: step {cur} appears twice in {path} (merge resumed runs explicitly)")
            steps[cur] = 0
            continue
        if cur is None or not s or re.match(r"(new|old):", s):
            continue
        if s.startswith("unknown step"):
            out.fail(f"compare: {s}")
            continue
        steps[cur] += 1
        rc = rc_of(s)
        if s.startswith("servers stopped"):
            if not re.search(r"alive=$", s):
                out.fail(f"compare: {s}")
            continue
        if rc is None:
            out.fail(f"compare: no rc in {s}")
        elif rc != 0:
            out.fail(f"compare: {s}")
        if " DIFFERENT" in s:
            out.review(f"compare: {s}")
        m = re.match(r"bench (old|new) (\S+) rc=0\b(.*)", s)
        if m:
            values = re.findall(r"(pp\d+|tg\d+) ([0-9.]+)", m.group(3))
            if not values:
                out.fail(f"compare: bench without values: {s}")
            for test, value in values:
                bench.setdefault((m.group(2), test, m.group(1)), []).append(float(value))
    if not steps:
        out.fail(f"compare: no steps in {path}")
    if "vlm" in steps:
        check_budget(sorted(glob.glob(os.path.join(os.path.dirname(path), "vlm_new_*.err"))), "compare: vlm", out)
    for step, n in steps.items():
        if step not in COMPARE_LINES:
            continue
        per_version, new_only = COMPARE_LINES[step]
        want = per_version * (2 if two else 1) * (2 if two and step in COMPARE_ABBA else 1) + new_only
        if n < want:
            out.fail(f"compare: step {step} has {n} of {want} result lines (interrupted?)")
        elif n > want and not step.startswith("bench"):
            out.fail(f"compare: step {step} has {n} result lines, expected {want}")
    for (model, test, v), new in sorted(bench.items()):
        if v != "new":
            if (model, test, "new") not in bench:
                out.fail(f"compare: bench {model} {test} has no new result")
            continue
        old = bench.get((model, test, "old"))
        if old is None:
            if two:
                out.fail(f"compare: bench {model} {test} has no old result")
            continue
        o, n = sum(old) / len(old), sum(new) / len(new)
        if o <= 0 or not math.isfinite(o) or not math.isfinite(n):
            out.fail(f"compare: bench {model} {test} invalid values {old} {new}")
            continue
        change = n / o - 1
        reps = f" (means of {len(old)}/{len(new)})" if len(old) > 1 or len(new) > 1 else ""
        msg = f"compare: bench {model} {test} {o:g} -> {n:g} ({change:+.1%}){reps}"
        (out.fail if change < -drop else out.note)(msg)


PROBE_LOG = re.compile(r"lat_us min (-?\d+) .* max (-?\d+) \| >5ms (\d+) >50ms (\d+) failed (\d+)")


def probe_csvs(d):
    for c in sorted(glob.glob(os.path.join(d, "**", "*.csv"), recursive=True)):
        with open(c, errors="replace") as f:
            if f.readline().strip() == "t_us,lat_us":
                yield c


def check_probe_dir(d, limit_ms, out):
    """vtcmlat CSVs (t_us,lat_us) under d; their .log, when present, adds the failed-sample count."""
    csvs = list(probe_csvs(d))
    if not csvs:
        out.fail(f"probe: no vtcmlat CSV in {d}")
        return
    worst = 0
    for c in csvs:
        name = os.path.relpath(c, d)[:-len(".csv")]
        lat = []
        lines = read_lines(c)
        next(lines, None)
        for line in lines:
            parts = line.strip().split(",")
            try:
                lat.append(int(parts[1]))
            except (IndexError, ValueError):
                out.fail(f"probe: {name}: bad line {line.strip()!r}")
        if not lat:
            out.fail(f"probe: {name}: no samples")
            continue
        mn, mx = min(lat), max(lat)
        if mn < 0:
            out.fail(f"probe: {name}: {sum(1 for v in lat if v < 0)} failed samples")
        if mx >= limit_ms * 1000:
            out.fail(f"probe: {name}: max {mx / 1000:.1f} ms >= {limit_ms:g} ms")
        if os.path.isfile(c + ".log"):
            m = PROBE_LOG.search(Path(c + ".log").read_text(errors="replace"))
            if not m:
                out.fail(f"probe: {name}: log without a latency summary (probe did not finish?)")
            elif int(m.group(5)) or int(m.group(4)):
                out.fail(f"probe: {name}: log reports failed {m.group(5)}, >50ms {m.group(4)}")
        worst = max(worst, mx)
    out.note(f"probe: {len(csvs)} CSVs in {d}, max {worst / 1000:.1f} ms")


def check_probe(path, limit_ms, out):
    n = 0
    for line in read_lines(path):
        m = re.match(r"probe (\S+):? (?:(\d+) samples, )?.*max=(-?\d+) ?us(?:, timeouts=(\d+))?", line)
        if not m:
            continue
        n += 1
        samples, us, timeouts = m.group(2), int(m.group(3)), m.group(4)
        bad = us < 0 or us >= limit_ms * 1000 or (samples is not None and int(samples) == 0) or (timeouts not in (None, "0"))
        (out.fail if bad else out.note)(f"probe: {m.group(1)} max {us / 1000:.1f} ms" +
                                        (f", {samples} samples, timeouts {timeouts}" if samples else ""))
    if n == 0:
        out.fail(f"probe: no probe lines in {path}")


class Out:
    def __init__(self, accept=()):
        self.level = 0  # 0 pass, 3 review, 1 fail
        self.findings = []
        self.accept = list(accept)  # [regex, reason, hits]

    def _add(self, kind, msg):
        self.findings.append({"kind": kind, "check": msg.split(":", 1)[0], "message": msg})

    def note(self, msg):
        print(f"  ok      {msg}")
        self._add("ok", msg)

    def review(self, msg):
        a = next((a for a in self.accept if a[0].search(msg)), None)
        if a:
            a[2] += 1
            print(f"  accept  {msg} ({a[1]})")
            self._add("accepted", f"{msg} ({a[1]})")
            return
        print(f"  REVIEW  {msg}")
        self._add("review", msg)
        if self.level == 0:
            self.level = 3

    def fail(self, msg):
        print(f"  FAIL    {msg}")
        self._add("fail", msg)
        self.level = 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ops")
    ap.add_argument("--long")
    ap.add_argument("--compare", action="append", default=[])
    ap.add_argument("--probe-dir", action="append", default=[])
    ap.add_argument("--probe", action="append", default=[])
    ap.add_argument("--contention", action="append", default=[])
    ap.add_argument("--known", default=os.path.join(HERE, "..", "tests", "known-failures.txt"))
    ap.add_argument("--known-budget", default=os.path.join(HERE, "..", "tests", "known-over-budget.txt"))
    ap.add_argument("--speed-drop", type=float, default=0.03)
    ap.add_argument("--probe-ms", type=float, default=25.0)
    ap.add_argument("--accept")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    if not 0 < a.probe_ms < math.inf:
        ap.error("--probe-ms must be finite and positive")
    accept = []
    if a.accept:
        for line in read_lines(a.accept, errors="strict"):
            line = line.strip()
            if line and not line.startswith("#"):
                pattern, _, reason = line.partition(" ")
                accept.append([re.compile(pattern), reason.strip() or "accepted", 0])
    out = Out(accept)
    if not (a.ops or a.long or a.compare or a.probe_dir or a.probe or a.contention):
        out.fail("nothing to check")
    if a.ops:
        check_ops(a.ops, load_known(a.known), out, read_known_budget(a.known_budget))
    if a.long:
        check_long(a.long, out, load_known(a.known))
    for f in a.compare:
        check_compare(f, a.speed_drop, out)
    for d in a.probe_dir:
        check_probe_dir(d, a.probe_ms, out)
    for f in a.probe:
        check_probe(f, a.probe_ms, out)
    for f in a.contention:
        check_budget([f], "contention", out, response_ms=a.probe_ms)
    for pattern, reason, hits in out.accept:
        if not hits:
            out.note(f"accept: {pattern.pattern} matched nothing ({reason})")
    verdict = {0: "PASS", 3: "REVIEW", 1: "FAIL"}[out.level]
    print(verdict)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"verdict": verdict, "args": vars(a), "findings": out.findings}, f, indent=1)
    return out.level


if __name__ == "__main__":
    sys.exit(main())
