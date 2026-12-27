#!/usr/bin/env python3
"""Per-op HTP time against a budget, from GGML_HEXAGON_PROFILE=1 logs.

Functional-safety firmware runs a periodic NSP self-test that needs VTCM and
HMX. A single op that holds them longer than the budget can make the self-test
miss its deadline (yield points are only between ops and inside some copies).
This groups the profile-op lines by op, shapes and types, and reports count,
mean, p95 and max time, flagging groups whose max exceeds the budget with !!.
The yields column is how often the ops of a group gave VTCM/HMX away inside
the op because another client asked ("-" for logs from builds that do not
report it): it shows that a release inside an op really happened in that run.
--min-yields OP=N (with --fail) requires at least N of them in the ops named OP.
--response-budget-ms MS checks profile-resource snapshots in contention runs.
Every profiled device in each log must have served a request. Hold time alone
does not imply a waiting peer.
--exempt OP=REGEX (repeatable) marks the groups of OP (or OP:tag) whose "dims  types" match REGEX
with xx and leaves them out of --fail: known over-budget groups that do not occur in real graphs
(tests/known-over-budget.txt, read by scripts/verdict.py --ops).
Ops that release VTCM/HMX inside the op when built with
GGML_HEXAGON_HTP_YIELD_IN_CPY / _IN_OPS / _BETWEEN_OPS (--yielding, see YIELDING) are marked
~~ instead: their op time is not the time the resources are held, at least on
the paths that yield. For builds without those options pass --yielding "".

usage: scripts/op-budget.py [--budget-ms 25] [--top 30] [--fail] [--min-yields OP=N] [--exempt OP=REGEX] LOG...
       (reads stdin when no LOG is given)
"""

import argparse
import math
import re
import sys
from collections import defaultdict

# ggml-hex: HTP0 profile-op CONT|src_transposed -> out|768:1024 -> 768:1024|f32 -> f32|...|usec 10629 cycles ...
LINE = re.compile(
    r"(?P<dev>HTP\d+(?::\d+)?) profile-op (?P<op>[A-Z_0-9+]+)\|(?P<fields>.*)\|usec (?P<usec>\d+) cycles (?P<cycles>\d+)"
)
YIELDS = re.compile(r" yields (\d+)(?=\s|$)")
# Records of concurrent sessions can end up on one line.
RECORD = re.compile(r"(?=HTP\d+(?::\d+)? profile-(?:op|resource)\b)")
RESOURCE = re.compile(
    r"(?P<dev>HTP\d+(?::\d+)?) profile-resource session response-max-us (?P<response>\d+) "
    r"requests (?P<requests>\d+) pending-us (?P<pending>\d+) hold-max-us \d+ releases \d+\b"
)


# Ops that release VTCM/HMX on request inside the op in builds with GGML_HEXAGON_HTP_YIELD_IN_CPY
# (CONT, CPY) and GGML_HEXAGON_HTP_YIELD_IN_OPS (flash attention, IM2COL, CONV_2D_DW, GET_ROWS, PAD, unary ops,
# SOFT_MAX, SET_ROWS, ARANGE, the binary ops, multi-row sorts, the HMX 2D matmul, UPSCALE), plus fence waits with GGML_HEXAGON_HTP_YIELD_BETWEEN_OPS.
# "OP:tag" only counts the op with that tag: the kernel
# path for matmuls and flash attention (e.g. hmx-tiled, hmx-flat for the HMX 2D matmul),
# otherwise multi-row or single-row.
YIELDING = ["CONT", "CPY", "FENCE_WAIT", "FLASH_ATTN_EXT", "IM2COL", "CONV_2D_DW", "GET_ROWS", "PAD",
            "MUL_MAT:hmx-tiled", "MUL_MAT:hmx-flat", "MUL_MAT:hmx-w8a8",
            "MUL_MAT+ADD:hmx-tiled", "MUL_MAT+ADD:hmx-flat", "MUL_MAT+ADD:hmx-w8a8",
            "MUL_MAT_NX:hmx-tiled", "MUL_MAT_NX:hmx-flat", "MUL_MAT_NX:hmx-w8a8",
            "MUL_MAT_NX_SWIGLU:hmx-tiled", "MUL_MAT_NX_SWIGLU:hmx-flat", "MUL_MAT_NX_SWIGLU:hmx-w8a8",
            "MUL_MAT_NX_GEGLU:hmx-tiled", "MUL_MAT_NX_GEGLU:hmx-flat", "MUL_MAT_NX_GEGLU:hmx-w8a8",
            "MUL_MAT_NX_GEGLU_QUICK:hmx-tiled", "MUL_MAT_NX_GEGLU_QUICK:hmx-flat", "MUL_MAT_NX_GEGLU_QUICK:hmx-w8a8",
            "MUL_MAT_NX_REGLU:hmx-tiled", "MUL_MAT_NX_REGLU:hmx-flat", "MUL_MAT_NX_REGLU:hmx-w8a8",
            "MUL_MAT_ID:hmx-tiled", "MUL_MAT_ID:hmx-flat", "MUL_MAT_ID:hmx-w8a8",
            "MUL_MAT_ID_NX:hmx-tiled", "MUL_MAT_ID_NX:hmx-flat", "MUL_MAT_ID_NX:hmx-w8a8",
            "MUL_MAT_LORA:hmx-tiled", "MUL_MAT_LORA:hmx-flat", "LORA_ADD:hmx",
            "SOFT_MAX", "SET_ROWS", "UPSCALE", "ARANGE", "ADD", "SUB", "MUL", "DIV", "ADD_ID", "ARGSORT:multi-row", "TOP_K:multi-row",
            "SCALE", "CLAMP", "LEAKY_RELU", "SQR", "SQRT", "NEG", "EXP", "SIGMOID", "SILU", "GELU",
            "GELU_QUICK", "GELU_ERF", "SOFTPLUS", "TANH", "ABS", "LOG", "RELU", "STEP",
            "NORM", "RMS_NORM", "RMS_NORM_MUL", "RMS_NORM_MUL_ADD", "L2_NORM", "TRI"]


def parse(stream, groups, yields, resources=None, path="stdin"):
    ok = True
    records = ((number, line, rec) for number, line in enumerate(stream, 1) for rec in RECORD.split(line))
    for number, line, rec in records:
        if resources is not None and "profile-resource" in rec:
            r = RESOURCE.match(rec)
            if not r or rec.count("profile-resource") != 1:
                print(f"!! {path}:{number}: malformed profile-resource line")
                ok = False
            # Session counters are repeated at every batch. Pending age can later drop to zero.
            if r:
                dev = r["dev"]
                prior = resources.get(dev, (0, 0, 0))
                values = (int(r["requests"]), int(r["response"]), int(r["pending"]))
                resources[dev] = tuple(map(max, prior, values))
            continue
        m = LINE.match(rec)
        if not m and resources is not None and "profile-op " in rec and "profile-resource" in line:
            print(f"!! {path}:{number}: malformed profile-op record next to a profile-resource record")
            ok = False
        if not m or m["op"] == "OPBATCH":
            continue
        if resources is not None:
            resources.setdefault(m["dev"], (0, 0, 0))
        fields = m["fields"].split("|")
        dims = fields[1] if len(fields) > 1 else ""
        types = fields[2] if len(fields) > 2 else ""
        key = (m["dev"], m["op"], dims, types, tag(m["op"], fields, dims))
        groups[key].append(int(m["usec"]))
        y = YIELDS.search(rec, m.end())
        if y:
            yields[key] += int(y[1])
    return ok


def check_responses(path, resources, limit_ms):
    if not resources:
        print(f"!! {path}: unmeasured (no resource profiles)")
        return False
    ok = True
    for dev, (requests, response, pending) in sorted(resources.items()):
        over = max(response, pending) >= limit_ms * 1000
        status = "over budget" if over else "unmeasured" if not requests else "ok"
        flag = "!!" if over or not requests else "  "
        print(f"{flag} {path} {dev}: {status}, requests {requests}, response-max-us {response}, pending-max-us {pending}")
        ok = ok and not over and requests > 0
    return ok


def tag(op, fields, dims):
    """Kernel path of matmuls and flash attention, else whether the first source has several rows."""
    last = fields[-1] if len(fields) > 4 else ""
    if (op.startswith("MUL_MAT") or op == "FLASH_ATTN_EXT" or op == "LORA_ADD") and " vtcm " in last:
        # "hmx-tiled vtcm N", or "hmx-tiled nhvx 4 vtcm N" since llama.cpp v1.0.0
        return last.split(" vtcm ")[0].split(" nhvx ")[0]
    ne = [int(x) for x in re.findall(r"\d+", dims.split(" ")[0])]
    return "multi-row" if len(ne) > 1 and math.prod(ne[1:]) > 1 else "single-row"


def is_yielding(op, tg, yielding):
    return op in yielding or f"{op}:{tg}" in yielding


def p95(values):
    s = sorted(values)
    return s[min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--budget-ms", type=float, default=25.0,
                    help="per-op budget in ms (default 25, half of a 50 ms self-test period)")
    ap.add_argument("--response-budget-ms", type=float, metavar="MS",
                    help="check release response and pending age in contention logs, require served requests")
    ap.add_argument("--top", type=int, default=30, help="rows to print, longest max first (0 = all)")
    ap.add_argument("--yielding", default=",".join(YIELDING),
                    help="ops that yield inside the op, marked ~~ and not counted for --fail "
                         "(default: those that do with GGML_HEXAGON_HTP_YIELD_IN_CPY, _IN_OPS and _BETWEEN_OPS)")
    ap.add_argument("--fail", action="store_true",
                    help="exit with 1 for an op or response budget failure or unmet --min-yields")
    ap.add_argument("--min-yields", action="append", default=[], metavar="OP=N",
                    help="expect at least N yields inside the ops named OP, or OP:tag (repeatable)")
    ap.add_argument("--exempt", action="append", default=[], metavar="OP=REGEX",
                    help="leave groups of OP (or OP:tag) whose 'dims  types' match REGEX out of --fail (repeatable)")
    args = ap.parse_args()
    if args.response_budget_ms is not None and not (0 < args.response_budget_ms < math.inf):
        ap.error("--response-budget-ms must be finite and positive")

    exempt = []
    for spec in args.exempt:
        name, _, rx = spec.partition("=")
        if not name or not rx:
            ap.error(f"--exempt {spec}: expected OP=REGEX")
        try:
            exempt.append([name, re.compile(rx), 0])
        except re.error as e:
            ap.error(f"--exempt {spec}: {e}")

    def exempted(op, dims, types, tg):
        hit = None
        for e in exempt:
            if e[0] in (op, f"{op}:{tg}") and e[1].search(f"{dims}  {types}"):
                hit = e
        return hit

    need = []
    for spec in args.min_yields:
        name, _, count = spec.partition("=")
        if not name or not count.isdigit():
            ap.error(f"--min-yields {spec}: expected OP=N")
        need.append((name, int(count)))

    groups = defaultdict(list)
    yields = defaultdict(int)  # only groups whose lines report yields
    responses_ok = True
    read_error = False

    def read_log(stream, path):
        resources = {} if args.response_budget_ms is not None else None
        ok = parse(stream, groups, yields, resources, path)
        if resources is not None:
            ok &= check_responses(path, resources, args.response_budget_ms)
        return ok

    if args.logs:
        for path in args.logs:
            try:
                with open(path, errors="replace") as f:
                    responses_ok &= read_log(f, path)
            except OSError as exc:
                print(f"!! {path}: {exc.strerror}")
                read_error = True
    else:
        responses_ok = read_log(sys.stdin, "stdin")

    if not groups:
        if read_error or (not responses_ok and args.fail):
            return 1
        print("op-budget: no profile-op lines (run with GGML_HEXAGON_PROFILE=1)", file=sys.stderr)
        return 2

    budget_us = args.budget_ms * 1000.0
    rows = sorted(groups.items(), key=lambda kv: max(kv[1]), reverse=True)
    yielding = {o.strip() for o in args.yielding.split(",") if o.strip()}
    over_all = [r for r in rows if max(r[1]) > budget_us and not is_yielding(r[0][1], r[0][4], yielding)]
    over_y = [r for r in rows if max(r[1]) > budget_us and is_yielding(r[0][1], r[0][4], yielding)]
    over = []
    for r in over_all:
        e = exempted(r[0][1], r[0][2], r[0][3], r[0][4])
        if e:
            e[2] += 1
        else:
            over.append(r)

    print(f"{'':2}{'max ms':>9} {'p95 ms':>9} {'mean ms':>9} {'count':>7} {'yields':>7}  op  dims  types  tag")
    for (dev, op, dims, types, tg), us in rows[: args.top or None]:
        flag = ""
        if max(us) > budget_us:
            flag = "~~" if is_yielding(op, tg, yielding) else "xx" if exempted(op, dims, types, tg) else "!!"
        key = (dev, op, dims, types, tg)
        ys = str(yields[key]) if key in yields else "-"
        print(f"{flag:2}{max(us) / 1000:9.2f} {p95(us) / 1000:9.2f} {sum(us) / len(us) / 1000:9.2f} {len(us):7d} {ys:>7}  "
              f"{dev} {op}  {dims}  {types}  {tg}")
    print(f"\n{len(over)} of {len(rows)} op groups exceed {args.budget_ms:g} ms"
          f" (plus {len(over_y)} of the yielding ops {','.join(sorted(yielding))})")
    for name, rx, hits in exempt:
        print(f"exempt {name} {rx.pattern}: {hits} group(s) over the budget")
    short = False
    if yields:
        print(f"{sum(yields.values())} yields inside ops")
    else:
        print("yields inside ops: not reported by this build")
    for name, count in need:
        got = sum(n for (_, op, _, _, tg), n in yields.items() if name in (op, f"{op}:{tg}"))
        ok = got >= count
        short = short or not ok
        print(f"{'ok' if ok else 'MISSING'}: {got} yields inside {name} (at least {count} expected)")
    return 1 if read_error or (args.fail and (over or short or not responses_ok)) else 0


if __name__ == "__main__":
    sys.exit(main())
