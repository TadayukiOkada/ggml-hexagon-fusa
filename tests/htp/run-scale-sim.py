#!/usr/bin/env python3
"""Build/run the exact F16 SCALE test (test-scale-f16.c) on the v73 ISA simulator.

The golden corpus is s*x + 0 in IEEE F32 (round to nearest even) converted to F16 (RNE), which is
what the CPU backend computes for SCALE with offset 0. SDK/tool locations are explicit arguments,
never embedded in the repository. The compile database is from the HTP ExternalProject.
"""
import argparse
import json
from pathlib import Path
import shlex
import struct
import subprocess

import numpy as np


def scales(n_random):
    s = [1.0, -1.0, 0.5, 2.0, 3.0, -3.0, 0.1, 0.22, 0.015625, 0.0078125, 12.0, 1 / 6, 1 / 3,
         np.nextafter(np.float32(1), np.float32(2)), np.nextafter(np.float32(2), np.float32(1)),
         1.5, 1.25, 1.000244140625, 0.999755859375, 65504.0, 1 / 65504, 2.0 ** -14, 2.0 ** -24,
         2.0 ** 15, 2.0 ** 16, 2.0 ** 40, 2.0 ** -40, 2.0 ** -100, 2.0 ** 100, 2.0 ** -126,
         1.1754942e-38 * 1.5, 3.0e38, -3.0e38, 2.0 ** 127, 2.0 ** -110]
    f32max = float(np.finfo(np.float32).max)
    s += [f32max, -f32max, -2.0 ** -126, -2.0 ** -100]
    # scales the exact path does not take (biased exponent 0 or 255): zero, subnormal, inf, NaN
    s += [0.0, -0.0, 2.0 ** -149, -(2.0 ** -140), float("inf"), float("-inf"), float("nan")]
    # the edges of the exact path (scale exponent 25..237) and one past them (scalar loop), both signs
    for es in (24, 25, 237, 238):
        for mant in (0x800000, 0xffffff):
            s.append(mant * 2.0 ** (es - 150))
            s.append(-mant * 2.0 ** (es - 150))
    # mantissa 0xfec18e: x = 0x3c05 (mx 1029) gives P = 2^34 - 58 and rounds M up to 2^24 (a carry
    # into the exponent); at these exponents e hits the F16 boundaries (2^-25 tie, 2^-14, 65520)
    for es in (25, 50, 86, 97, 101, 112, 113, 127, 142, 200, 237):
        s.append(0xfec18e * 2.0 ** (es - 150))
        s.append(-0xfec18e * 2.0 ** (es - 150))
    rng = np.random.default_rng(1210)
    # random mantissas over a wide exponent range, both signs
    r = np.exp2(rng.uniform(-30, 30, n_random)) * rng.choice([-1.0, 1.0], n_random)
    # random mantissas near 1 (the common case: residual/attention multipliers)
    q = rng.uniform(0.01, 4, n_random)
    return [np.float32(v) for v in list(s) + list(r) + list(q)]


def golden(out, n_random):
    x = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
    blob = bytearray()
    ss = scales(n_random)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for s in ss:
            y = (np.float32(s) * x + np.float32(0)).astype(np.float32)
            blob += struct.pack("<f", float(s)) + y.astype(np.float16).view(np.uint16).tobytes()
    (out / "scale-f16-golden.bin").write_bytes(struct.pack("<I", len(ss)) + blob)
    return len(ss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdk", required=True, type=Path)
    ap.add_argument("--tools", required=True, type=Path, help="HEXAGON_Tools version directory (contains Tools/)")
    ap.add_argument("--compile-commands", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--random", type=int, default=40, help="random scales per group")
    ap.add_argument("--timeout", type=int, default=10800, help="seconds per simulator run (the full test takes over an hour)")
    ap.add_argument("--bench", action="store_true", help="also run bench-scale-f16 (cycle counts)")
    ap.add_argument("--bench-only", action="store_true")
    ap.add_argument("--f32", action="store_true", help="only run the fast F32 small-tensor exact SCALE test (test-scale-f32)")
    args = ap.parse_args()
    out, sdk = args.out.resolve(), args.sdk.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tools = args.tools.resolve() / "Tools"
    db = json.loads(args.compile_commands.read_text())
    entry = next(x for x in db if x["file"].endswith("/unary-ops.c"))
    flags = entry.get("arguments") or shlex.split(entry["command"])
    flags = [x for x in flags if not x.startswith("-flto")]
    cwd = entry.get("directory")
    if not args.bench_only and not args.f32:
        n = golden(out, args.random)
        print(f"golden: {n} scales", flush=True)
    (out / "q6ss.cfg").write_text(f"{tools}/lib/iss/qtimer.so --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1\n{tools}/lib/iss/l2vic.so 32 0xab010000\n")
    (out / "osam.cfg").write_text(f"{sdk}/rtos/qurt/computev73/debugger/lnx64/qurt_model.so\n")
    runner = next((sdk / "libs/run_main_on_hexagon/ship").glob("hexagon_*_v73/run_main_on_hexagon_sim"))
    if args.f32:
        names = ["test-scale-f32"]
    elif args.bench_only:
        names = ["bench-scale-f16"]
    else:
        names = ["test-scale-f32", "test-scale-f16"] + (["bench-scale-f16"] if args.bench else [])
    for name in names:
        obj, so = out / (name + ".o"), out / (name + ".so")
        cmd = list(flags)
        cmd[cmd.index("-o") + 1] = str(obj)
        src_idx = cmd.index(entry["file"]) if entry["file"] in cmd else cmd.index("-c") + 1
        cmd[src_idx] = str(Path(__file__).resolve().with_name(name + ".c"))
        cmd += ["-Wno-unused-function", "-Wno-unused-variable", "-Wno-format"]
        subprocess.run(cmd, cwd=cwd, check=True)
        subprocess.run([str(tools / "bin/hexagon-clang"), "-mv73", "-shared", "-G0", "-fpic",
                        "-Wl,-Bsymbolic", "-Wl,--no-threads", str(obj), "-o", str(so), "-lc"], check=True)
        cmd = [str(tools / "bin/hexagon-sim"), "-mv73na_1", "--simulated_returnval", "--usefs", str(out),
               "--pmu_statsfile", str(out / (name + ".pmu.txt")), "--cosim_file", str(out / "q6ss.cfg"),
               "--l2tcm_base", "0xd800", "--rtos", str(out / "osam.cfg"),
               str(sdk / "rtos/qurt/computev73/sdksim_bin/runelf.pbn"), "--", str(runner), "--" + str(so), "100"]
        (out / (name + ".command.json")).write_text(json.dumps(cmd, indent=2))
        with (out / (name + ".log")).open("w") as log:
            subprocess.run(cmd, cwd=out, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout, check=True)
        text = (out / (name + ".log")).read_text(errors="replace")
        if "PASS " not in text:
            raise RuntimeError(f"{name}: simulator exited without a PASS marker")
        for line in text.splitlines():
            if line.startswith(("PASS ", "BENCH ", "known ")):
                print(line, flush=True)

if __name__ == "__main__":
    main()
