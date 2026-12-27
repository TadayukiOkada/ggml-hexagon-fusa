#!/usr/bin/env python3
"""Build/run the exact F16 SCALE test (test-scale-f16.c) on the v73 ISA simulator.

The golden corpus is s*x + 0 in IEEE F32 (round to nearest even) converted to F16 (RNE), which is
what the CPU backend computes for SCALE with offset 0. --tanh-f16 instead checks the F16 tanh of
htp-v73-tanh.h (test-tanh-f16.c) over all F16 inputs, --rope-powers the ROPE angle powers of
htp-v73-rope.h (test-rope-powers.c), and --gdn-out the F16 result of GATED_DELTA_NET of
htp-v73-gdn.h (test-gdn-out.c). SDK/tool locations are explicit arguments,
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


def check_tanh_f16(path):
    """All F16 inputs against tanh in F64: error bounds, |y| <= 1, odd symmetry, exact ends (NaN is not checked).

    The kernel measures 2.18 ulp and 1.04e-3; the bounds leave room for small changes of the shared exp2.
    Also says whether hvx_vec_tanh_f16 would pass, in which case the fork's function can go."""
    x = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float64)
    new, pair, old = np.fromfile(path, np.uint16).reshape(3, 65536)
    fin = np.isfinite(x)
    ref = np.tanh(x[fin])
    ulp = np.spacing(np.abs(ref).astype(np.float16)).astype(np.float64)
    err = {}
    for name, bits in (("tanh (fork)", new), ("tanh pair (fork)", pair), ("hvx_vec_tanh_f16", old)):
        d = np.abs(bits.view(np.float16).astype(np.float64)[fin] - ref)
        near0 = np.abs(x[fin]) < 0.03
        err[name] = (d.max(), (d / ulp).max(), np.sqrt(np.mean(d[near0] ** 2)))
        print("BENCH %-22s max error %.2e, %.2f ulp; rms for |x| < 0.03 %.1e" % (name, *err[name]))

    def problems(name, y):
        e_abs, e_ulp, _ = err[name]
        bad = []
        if not (e_ulp <= 2.5 and e_abs <= 1.2e-3):
            bad.append("error bound")
        if not np.all((y[~np.isnan(x)] & 0x7fff) <= 0x3c00):
            bad.append("|y| > 1")
        if not np.array_equal(y[:0x7c01] ^ 0x8000, y[0x8000:0xfc01]):
            bad.append("odd symmetry")
        if [int(y[i]) for i in (0x0000, 0x8000, 0x7c00, 0xfc00)] != [0x0000, 0x8000, 0x3c00, 0xbc00]:
            bad.append("zero/infinity")
        return bad

    print("BENCH hvx_vec_tanh_f16 would", "fail: " + ", ".join(b) if (b := problems("hvx_vec_tanh_f16", old)) else "pass")
    bad = problems("tanh (fork)", new)
    if [i for i in np.where(~np.isnan(x) & (new != pair))[0] if i != 0x8000] or (pair[0x8000] & 0x7fff):
        bad.append("the pair form differs")  # -0 may become +0: qf32 has no signed zero
    if bad:
        raise RuntimeError("tanh-f16: " + ", ".join(bad))
    print("PASS tanh-f16: all F16 inputs")


def rope_scales():
    """freq_base^(-2 / dims) of common ROPE settings, then random scales; 8192 in all."""
    f = np.float32
    real = [np.power(f(b), f(-2) / f(n), dtype=f) for b in (1e4, 1e5, 1.5e5, 5e5, 1e6, 2e6, 3e6, 5e6, 1e7)
            for n in (16, 20, 24, 32, 36, 40, 48, 64, 72, 80, 96, 112, 128, 160, 192, 256, 384, 512, 768, 1024)]
    rnd = np.random.default_rng(1).uniform(0.05, 0.9999, 8192 - len(real))
    return np.concatenate([np.array(real, f), rnd.astype(f)])


def check_rope_powers(path, scales):
    """scale^k for k < 32 in F64; the error must stay near F32 rounding (1.23e-6 measured)."""
    y = np.fromfile(path, np.float32).reshape(-1, 32).astype(np.float64)
    e = np.abs(y - scales.astype(np.float64)[:, None] ** np.arange(32)).max()
    print("BENCH rope powers: max error %.2e over %d scales" % (e, len(scales)))
    if not e <= 2e-6:
        raise RuntimeError("rope-powers: error bound")
    print("PASS rope-powers: all scales")


def gdn_inputs():
    """The two terms in tiles of 32 x 32 values, 64 calls of 64 x 128: random and nearly cancelling, 1e-5 to 2e4."""
    r = np.random.default_rng(1223)
    size = (64, 64 * 128)
    mag = np.repeat(np.array([1e-5, 1e-4, 1e-3, 1e-2, 1.0, 1e2, 1e3, 2e4]), 8)[:, None]
    a = np.clip(r.normal(size=size) * mag, -65504, 65504)
    b = np.where((np.arange(64) % 2 == 0)[:, None], r.normal(size=size) * mag, -a * (1 + 0.02 * r.normal(size=size)))
    return np.stack([a, np.clip(b, -65504, 65504)]).astype(np.float16)


def check_gdn_out(path):
    """scale * (a + b) in F64 (exact), with the F16 value of the scale. The fork must return one of the nearest F16 values."""
    x = gdn_inputs().astype(np.float64)
    y = np.fromfile(path, np.float16).reshape(3, 64, -1)

    def rows(t, s_v):  # tiles hold rows in pairs, values interleaved; the output holds 64 rows of s_v
        return t[:, :64 * s_v].reshape(64, 2, s_v // 32, 16, 32, 2).transpose(0, 1, 3, 5, 2, 4).reshape(64, -1)

    total = x[0] + x[1]
    ref = total * float(np.float16(np.float32(0.08838834764831845)))
    bad = False
    for name, got, want in (("fork, S_v 128", y[0], rows(ref, 128)), ("fork, S_v 64", y[2, :, :64 * 64], rows(total * 0.125, 64)),
                            ("upstream's qf16", y[1], ref)):
        once = want.astype(np.float16)
        got = got.astype(np.float64)
        ulp = np.spacing(np.abs(once)).astype(np.float64)
        # a tie may go either way, also when a much smaller term, which qf32 drops, decides it
        wrong = ~(np.abs(got - want) <= np.abs(once - want) + 1e-3 * ulp)
        with np.errstate(invalid="ignore", over="ignore"):
            nmse = ((got - want) ** 2).sum(1) / (want ** 2).sum(1)
            print("BENCH gdn out %-16s %d of %d not the nearest, max %.3g ulp, NMSE by size (random) %s, %.2f %% lost"
                  % (name, wrong.sum(), wrong.size, np.nanmax(np.abs(got - want) / ulp), " ".join("%.0e" % v for v in nmse[::8]),
                     100 * ((got == 0) & (once != 0)).mean()))
        bad |= name.startswith("fork") and bool(wrong.any())
    if bad:
        raise RuntimeError("gdn-out: not the nearest F16 value")
    print("PASS gdn-out: one rounding")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdk", required=True, type=Path)
    ap.add_argument("--tools", required=True, type=Path, help="HEXAGON_Tools version directory (contains Tools/)")
    ap.add_argument("--compile-commands", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--arch", default="73", help="Hexagon ISA version (e.g. 73, 75)")
    ap.add_argument("--random", type=int, default=40, help="random scales per group")
    ap.add_argument("--timeout", type=int, default=10800, help="seconds per simulator run (the full test takes over an hour)")
    ap.add_argument("--bench", action="store_true", help="also run bench-scale-f16 (cycle counts)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--bench-only", action="store_true")
    mode.add_argument("--f32", action="store_true", help="only run the fast F32 small-tensor exact SCALE test (test-scale-f32)")
    mode.add_argument("--tanh-f16", action="store_true", help="only run the F16 tanh test (test-tanh-f16)")
    mode.add_argument("--rope-powers", action="store_true", help="only run the ROPE angle power test (test-rope-powers)")
    mode.add_argument("--gdn-out", action="store_true", help="only run the GATED_DELTA_NET F16 result test (test-gdn-out)")
    mode.add_argument("--fa-mask", action="store_true", help="only test finite Flash Attention masks")
    mode.add_argument("--q8-fwht", action="store_true", help="compare v73 Q8_0 FWHT stores with the generic kernel")
    mode.add_argument("--q4-hmx", action="store_true", help="only test tiled Q4_0 conversion for FP16 and W8A8 HMX")
    mode.add_argument("--ssm-silu", action="store_true", help="only check the v73 SSM SiLU tile and reciprocal")
    args = ap.parse_args()
    out, sdk = args.out.resolve(), args.sdk.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tools = args.tools.resolve() / "Tools"
    db = json.loads(args.compile_commands.read_text())
    entry = next(x for x in db if x["file"].endswith("/unary-ops.c"))
    flags = entry.get("arguments") or shlex.split(entry["command"])
    flags = [x for x in flags if not x.startswith("-flto")]
    cwd = entry.get("directory")
    if not args.bench_only and not args.f32 and not args.tanh_f16 and not args.rope_powers and not args.gdn_out and not args.fa_mask and not args.q8_fwht and not args.q4_hmx and not args.ssm_silu:
        n = golden(out, args.random)
        print(f"golden: {n} scales", flush=True)
    arch = args.arch.lstrip("v")
    (out / "q6ss.cfg").write_text(f"{tools}/lib/iss/qtimer.so --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1\n{tools}/lib/iss/l2vic.so 32 0xab010000\n")
    (out / "osam.cfg").write_text(f"{sdk}/rtos/qurt/computev{arch}/debugger/lnx64/qurt_model.so\n")
    runner = next((sdk / "libs/run_main_on_hexagon/ship").glob(f"hexagon_*_v{arch}/run_main_on_hexagon_sim"))
    if args.rope_powers:
        names = ["test-rope-powers"]
        rope_scales().tofile(out / "rope-scales.bin")
    elif args.gdn_out:
        names = ["test-gdn-out"]
        gdn_inputs().tofile(out / "gdn-in.bin")
    elif args.tanh_f16:
        names = ["test-tanh-f16"]
    elif args.fa_mask:
        names = ["test-fa-mask"]
    elif args.ssm_silu:
        names = ["test-ssm-silu"]
    elif args.q8_fwht:
        names = ["test-q8-fwht"]
    elif args.q4_hmx:
        names = ["test-q4-hmx", "test-q4-w8a8"]
    elif args.f32:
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
        subprocess.run([str(tools / "bin/hexagon-clang"), f"-mv{arch}", "-shared", "-G0", "-fpic",
                        "-Wl,-Bsymbolic", "-Wl,--no-threads", str(obj), "-o", str(so), "-lc"], check=True)
        cmd = [str(tools / "bin/hexagon-sim"), f"-mv{arch}na_1", "--simulated_returnval", "--usefs", str(out),
               "--pmu_statsfile", str(out / (name + ".pmu.txt")), "--cosim_file", str(out / "q6ss.cfg"),
               "--l2tcm_base", "0xd800", "--rtos", str(out / "osam.cfg"),
               str(sdk / f"rtos/qurt/computev{arch}/sdksim_bin/runelf.pbn"), "--", str(runner), "--" + str(so), "100"]
        (out / (name + ".command.json")).write_text(json.dumps(cmd, indent=2))
        with (out / (name + ".log")).open("w") as log:
            subprocess.run(cmd, cwd=out, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout, check=True)
        text = (out / (name + ".log")).read_text(errors="replace")
        if "PASS " not in text:
            raise RuntimeError(f"{name}: simulator exited without a PASS marker")
        for line in text.splitlines():
            if line.startswith(("PASS ", "BENCH ", "known ")):
                print(line, flush=True)
    if args.tanh_f16:
        check_tanh_f16(out / "tanh-f16.bin")
    if args.rope_powers:
        check_rope_powers(out / "rope-powers.bin", rope_scales())
    if args.gdn_out:
        check_gdn_out(out / "gdn-out.bin")

if __name__ == "__main__":
    main()
