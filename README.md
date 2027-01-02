# ggml-hexagon-fusa

An out-of-tree build of the ggml Hexagon (HTP) backend for
[llama.cpp](https://github.com/ggml-org/llama.cpp), maintained for
**Hexagon v73 NSPs running functional-safety (FuSa) DSP firmware**.

It builds `libggml-hexagon.so` (the host side, loaded with
`GGML_BACKEND_DL`) and `libggml-htp-v73.so` (the DSP side) from one
source tree, against a pinned, unmodified llama.cpp submodule. Use the
matching host library, skel and `ggml-base` from the package. The main,
NeMo and SenseVoice builds each adapt a build-tree copy of ggml's backend
dispatcher to check session status and host buffer access.

> Status: work in progress. Built and tested on an HTP v73 FuSa board and a
> QCS9075 (v73) development kit; interfaces may still change.
>
> "FuSa" names the DSP firmware this backend runs alongside. The backend itself
> is not developed or assessed to any functional-safety standard, and this
> project is not affiliated with or endorsed by Qualcomm.

## Scope

- **Primary target:** HTP v73 with FuSa firmware. This is where
  optimization and long-run reliability work happens.
- **Other generations (v75, v79, v81):** kept building and checked from
  time to time. If one breaks it gets fixed, but it is not tuned.
- **Runtime:** plain llama.cpp tools (`llama-cli`, `llama-server`,
  `llama-mtmd-cli`, `llama-bench`, ...), and optionally NeMo-Speech.cpp
  speech recognition (below).

## Building

### Preparing the tools

All on an x86-64 Linux host.

| Tool | Version | How to get it |
|---|---|---|
| Cross toolchain for aarch64 (`OE_TOOLCHAIN_ROOT`) | GCC 11 with a sysroot of glibc 2.35 or older | A or B below |
| Hexagon SDK for the FuSa host (`HEXAGON_SDK_ROOT`, `HEXAGON_TOOLS_ROOT`) | 6.6.0.0 with its tools 19.0.07 | Qualcomm Package Manager: `qpm-cli --install hexagonsdk6.x -v 6.6.0.0` |
| Hexagon SDK for non-FuSa presets (same variables) | SDK build 6.7.0.1 with tools 21.0.04 | SDK package 6.7.0.0 or the container in [toolchain.json](ggml/src/ggml-hexagon/toolchain.json) |
| Hexagon SDK 5.5.x (`HEXAGON_HTP_SDK_ROOT`, `HEXAGON_HTP_TOOLS_ROOT`) | 5.5.7.0 with its tools 8.7.06 | `qpm-cli --install hexagonsdk5.x -v 5.5.7.0` |
| SWIV build utility (`SWIV_BUILD_UTILITY`) | the one of the board's BSP | the BSP build tree of the board's software; the FuSa presets stop without it |
| FuSa cDSP shell (`GGML_HEXAGON_FUSA_SHELL`, optional) | the one of the board's BSP | the same BSP build tree; used only to check the skel's imports |
| cmake 3.21 or later, ninja, git, python3 | | the host's packages |

`qpm-cli` needs a Qualcomm account (`qpm-cli --login`); `qpm-cli --info hexagonsdk6.x` shows where each
version was installed.

The `arm64-oe-linux-*` presets find the cross compiler and the target sysroot in the layout of Qualcomm's
OE SDK:

```
$OE_TOOLCHAIN_ROOT/sysroots/x86_64-qtisdk-linux/usr/bin/aarch64-oe-linux/aarch64-oe-linux-{gcc,g++,ar,...}
$OE_TOOLCHAIN_ROOT/sysroots/armv8a-oe-linux/       # target sysroot (glibc, libstdc++)
```

Any GCC 11 toolchain can be made into this layout with symbolic links. The two below both build the FuSa
presets and gave the same output on an SA8255P board. Do not use GCC 12 or later: it needs
`GLIBCXX_3.4.30`, which a glibc 2.35 / libstdc++ 6.0.29 image does not have.

**A. Arm GNU Toolchain 11.3.rel1** (public; GCC 11.3.1 with its own glibc 2.35 sysroot). Download
`arm-gnu-toolchain-11.3.rel1-x86_64-aarch64-none-linux-gnu.tar.xz` and its `.sha256asc` from the README of
branch `releases/11.3.rel1` of https://gitlab.arm.com/tooling/gnu-toolchains-for-arm, then:

```sh
sha256sum -c arm-gnu-toolchain-11.3.rel1-x86_64-aarch64-none-linux-gnu.tar.xz.sha256asc
tar -xf arm-gnu-toolchain-11.3.rel1-x86_64-aarch64-none-linux-gnu.tar.xz -C <dir>
T=<dir>/arm-gnu-toolchain-11.3.rel1-x86_64-aarch64-none-linux-gnu
R=<toolchain root>; B=$R/sysroots/x86_64-qtisdk-linux/usr/bin/aarch64-oe-linux; mkdir -p $B
for t in $T/bin/aarch64-none-linux-gnu-*; do n=$(basename $t); ln -s $t $B/${n/aarch64-none-linux-gnu-/aarch64-oe-linux-}; done
ln -s $T/aarch64-none-linux-gnu/libc $R/sysroots/armv8a-oe-linux
export OE_TOOLCHAIN_ROOT=$R
```

**B. SDK of the board's image** (`bitbake meta-toolchain` in the image's Yocto tree; the same compiler and
glibc as the image). A Yocto SDK installs with other directory names; add two links. Install with
`LD_LIBRARY_PATH` unset: the installer's set-up script stops when it is set.

```sh
env -u LD_LIBRARY_PATH ./oecore-x86_64-<machine>-toolchain-<version>.sh -y -d <toolchain root>
ln -s x86_64-oesdk-linux    <toolchain root>/sysroots/x86_64-qtisdk-linux
ln -s <machine>-oe-linux    <toolchain root>/sysroots/armv8a-oe-linux
export OE_TOOLCHAIN_ROOT=<toolchain root>
```

The build steps below are the same for A and B. Afterwards, check that no binary needs more than the image
has (here on the `--split` package of the next section):

```sh
X=$OE_TOOLCHAIN_ROOT/sysroots/x86_64-qtisdk-linux/usr/bin/aarch64-oe-linux/aarch64-oe-linux
for f in pkg/bin/* pkg/lib/*.so*; do $X-readelf -V "$f" 2>/dev/null; done | grep -oE '(GLIBC|GLIBCXX|CXXABI)_[0-9.]+' | sort -uV | awk -F_ '{m[$1]=$0} END {for (k in m) print m[k]}'
# a glibc 2.35 / libstdc++ 6.0.29 image has up to GLIBC_2.35 and GLIBCXX_3.4.29
```

### Configure and build

Clone with the submodules (`git submodule update --init`). `git clone --recursive`
also works but fetches the submodules of NeMo-Speech.cpp, which this build does not use.
The presets read the SDK locations from the environment:

| Preset | For | Environment |
|---|---|---|
| `arm64-oe-linux-v73-fusa` | v73 on FuSa firmware: skel from an older SDK, both yield options, SWIV CRC, skel checks | `OE_TOOLCHAIN_ROOT`, `HEXAGON_SDK_ROOT`/`HEXAGON_TOOLS_ROOT` (host side, SDK 6.x), `HEXAGON_HTP_SDK_ROOT`/`HEXAGON_HTP_TOOLS_ROOT`/`HEXAGON_HTP_TOOLV` (skel), `SWIV_BUILD_UTILITY`, optionally `GGML_HEXAGON_FUSA_SHELL` |
| `arm64-oe-linux-v73-fusa-asr` | the same, plus speech recognition (below) | as above |
| `arm64-oe-linux-release` | upstream defaults on an OpenEmbedded image | `OE_TOOLCHAIN_ROOT`, `HEXAGON_SDK_ROOT`, `HEXAGON_TOOLS_ROOT` |
| `arm64-linux-release` | upstream defaults, clang cross build (the `arm64-linux` toolchain container) | `HEXAGON_SDK_ROOT`, `HEXAGON_TOOLS_ROOT` |
| `arm64-android-release` | upstream defaults on Android (the `arm64-android` toolchain container) | `ANDROID_NDK_ROOT`, `HEXAGON_SDK_ROOT`, `HEXAGON_TOOLS_ROOT` |

The non-FuSa presets enable `GGML_HEXAGON_VALIDATE_TOOLCHAIN` by default.
The Android preset also requires NDK 29. The FuSa presets use separate host
and skel SDKs and leave this manifest check off by default.

For the FuSa skel, use the Hexagon tools bundled with SDK 5.5.x (8.7.06;
`HEXAGON_HTP_TOOLS_ROOT=$HEXAGON_HTP_SDK_ROOT/tools/HEXAGON_Tools/8.7.06`,
`HEXAGON_HTP_TOOLV=toolv87`). Tools 8.6.05 build a skel that loads and runs
but drifts in single-token gemma decoding (KL divergence against the CPU
about 8x higher). 8.7.10 emits the same code as 8.7.06; 19.0.x also works
but changes all numerics slightly.

```sh
cmake --preset arm64-oe-linux-v73-fusa -B build
cmake --build build -j
scripts/package.sh build pkg          # flat directory with run.sh and BUILD_INFO.txt
scripts/package.sh --split build pkg  # bin/ + lib/, the layout of an upstream install
```

`libggml-hexagon.so` and `libggml-htp-v*.so` embed one build ID; session
initialization fails (throwing an exception instead of aborting the process)
when the skel comes from another build. `hexagon-build-id.txt` in the
build directory and `BUILD_INFO.txt` in a package carry it, and every session
logs it (`ggml-hex: HTP0 build ...`). The first three fields identify the
commit, source digest and yield settings. The following `f.ap0` or `f.ap1`
identifies the fork and whether autonomous preemption is compiled in.

## Testing

- `test-backend-ops-hex` is upstream `test-backend-ops` with `tests/patches/*.patch`
  applied at configure time (extra cases for this backend).
- `scripts/device-tests.sh <package> <out> [--ops] [--long] [--leak] [--rows] [--split] [--bench MODEL]`
  runs on the target: per-op tests against the CPU, the long single ops with
  `GGML_HEXAGON_PROFILE=1`, the tensor metadata check, the check that a row of a
  2 to 4 row matmul has the bits of the row computed alone, and `llama-bench`.
- `test-hexagon-repack` checks the host weight conversion without opening a
  DSP session. It compares every byte with the whole-matrix packer at row
  and chunk boundaries, including partial tiles and multi-slice weights.
  It checks which packing path ran and unpacks lossless test inputs.
  On native Linux, build with `-DGGML_HEXAGON_STUB=ON -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=ON`
  and run `ctest --test-dir <build> -R '^hexagon-repack'`. The failure test
  checks scratch allocation, each worker launch, and backend `graph_optimize` /
  `graph_compute` OOM recovery in a separate test executable.
- Run `test-hexagon-split-state`, `test-hexagon-split-norm`,
  `test-hexagon-index-split`, and `test-hexagon-profile` on the target
  (`scripts/device-tests.sh --split`, which also runs `test-hexagon-repack`).
  They split graphs at evaluation callbacks and check the tensors read after
  each split, index-scale lowering across splits, and asynchronous profile label
  stability. The state test covers shared and private views of normalization
  and matrix product results, reuse of convolution input storage, Q/K views,
  V-range views across splits, recurrent state gather and the state copied out
  of Gated Delta Net. It also checks both branches of the unsplit graphs.
  Set `GGML_HEXAGON_PROFILE=1` to inspect the fused operations and
  `GGML_HEXAGON_OPFUSION=0` for the unfused control.
- `test-hexagon-metadata` (`--leak`, seconds) allocates graphs again and again with
  views of a weight, of a KV-cache-like tensor and scratch views, checks the
  results, and fails if the backend's tensor metadata of a buffer grows.
  Since llama.cpp v1.0.0 the backend keeps no per-tensor metadata, so the count is
  always 0; the test still checks the results of the repeated graphs.
- `scripts/compare-packages.sh <new> <old|-> <kit> <out> <step>...` compares two
  packages on the target, step by step (LLM text and speed, `llama-bench`, a
  12.7k-token prefill, NeMo and SenseVoice outputs, both servers on one HTP), on
  the fixed models, audio and prompts listed in `tests/test-kit.txt` (not in this
  repository; `tests/data/long_prompt.txt` is the source of the prompts).
- `scripts/rss-soak.py` sends back-to-back requests to a running
  `sensevoice-server` (`--pcm`) or `nemo-speech serve` (`--multipart`) and fails
  if the server's resident memory keeps growing.
- `scripts/op-budget.py <out>/long_*.log` lists the longest ops against a per-op
  budget (default 25 ms, half of a 50 ms self-test period).
- `scripts/check-skel.sh` checks a skel for the SWIV CRC section and, given the
  firmware shell, for imports the shell does not export. FuSa builds run it.
- `scripts/release-build.sh <out>` runs every local check of an import in one go
  (FuSa build and packages, all HTP generations, the CPU SenseVoice tests, the
  STUB tests with autonomous preemption off and on, the v73 ISA simulator
  and the offline tests) and records each step in `<out>/results.jsonl`.
  Set `ALL_HEXAGON_SDK_ROOT` and `ALL_HEXAGON_TOOLS_ROOT` to the non-FuSa
  SDK and tools. Running `--only sim` requires a prior `fusa` build in the
  same output directory.
- `scripts/target-suite.sh --evk|--fusa <new> <old> <kit> <out>` runs the device
  regression on a target in a fixed order (all ops, long ops with a VTCM/HMX
  probe, the package comparison, a 300 s ASR input); `--fusa` refuses the groups
  that are unsafe on functional-safety firmware. `scripts/verdict.py` turns the
  results into PASS / REVIEW / FAIL: every expected result must be there, known
  op failures are listed in `tests/known-failures.txt`, speed may drop by 3 %.
- `tests/release/` tests these scripts offline (`python3 -m unittest discover -s tests/release`).
- CI builds the Android and Linux presets for all HTP generations and runs the CPU
  SenseVoice and offline release tests.

With `GGML_HEXAGON_PROFILE=1`, each batch also logs a `profile-resource` line
with VTCM/HMX maxima since the session opened (not per batch).
`response-max-us` (release request to release) is the delay a waiting self-test
or peer sees; `hold-max-us` also counts holds nobody asked to end, so it can be
as long as a whole batch.

For a run with a competing VTCM client, use
`scripts/op-budget.py --fail --response-budget-ms 25 profile.log` or
`scripts/verdict.py --contention profile.log --probe-ms 25`.
Use one run per log. Each profiled device must report a served request.
Both the maximum response and the greatest pending age must be strictly below
the limit (25,000 us fails at 25 ms), including for ops with internal yields.
Bounded in-op yields require a dedicated DSP main thread (reported via
`HTP_PREEMPT_FLAG_DEDICATED_MAIN`). With `GGML_HEXAGON_HTP_YIELD_IN_OPS` and
a positive op budget (the FuSa default), startup rejects callback fallback
before submitting work. Other cooperative configurations can still use the
callback with between-op yields. Forced mode always requires a dedicated main.
Keep the external latency probe to cover requests outside the recorded batches.

When a graph first uses an eligible weight, the host converts it in place.
For dense 2D Q4_0, Q6_K, Q8_0 and F16 weights, temporary copies are
limited to 8 MiB in total if 128 rows fit. Above 128 KiB each worker
copies 32 rows at a time for Q4_0 and Q8_0, whose row sizes stay unchanged.
The caller allocates scratch for all workers before modifying any rows.
If a thread cannot start, the caller packs the remaining ranges while
the existing workers finish their own tiles.
Large Q6_K and F16 weights are packed from the end so expanding Q6_K
tiles cannot overwrite unread rows. Other shapes and formats keep the
whole-tensor copy.

Fusion checks the original graph use counts before dropping a shared
intermediate. In particular, the state tail of Gated Delta Net can go
directly to its destination only when the copy is its sole reader.
Other readers of the score prefix can still use the fused operation.

On v73, a broadcast RMS normalization followed by an in-place NEOX RoPE
can keep the rounded F16 rows in VTCM. This path requires 128 elements
per head, 4 or 16 heads, 512 tokens and four HVX workers. A pending
release between operations writes the rows back before yielding. A
separate W8A8 SwiGLU path packs full 32-by-64 output blocks directly
for the 512-row, 2048-to-7680 Q4_0 projection.

Each session keeps the last `GGML_HEXAGON_GRAPH_CACHE` (default 4, at least 1)
prepared graphs: weight repack, fusion, kernel parameters and lowering are done
once per llama graph and reused while llama reuses the graph. All backends of
one device share the session, so two models on one device (e.g. a speculative
drafter and its target) alternate graphs; with one entry, each of their graphs
was prepared again on every call (about 4.5 ms for the Gemma 4 E2B target on
v73). A graph that llama never reuses (a new shape on every request, as in the
speech models) holds no more memory than before: one entry is on probation, and
a new graph replaces the previous unproven one. A graph stays once it is used
again (a hit, or it comes back after it was replaced). A cached graph is used only while every tensor it touches has the host
flags and data pointer it had when it was prepared; a write to a tiled weight
drops all entries. `GGML_HEXAGON_GRAPH_CACHE=1` keeps only the last graph.
The `graph_dispatch` records of the I/O trace below show `cache_hit`.

`GGML_HEXAGON_IO_TRACE=<new-file.jsonl>` enables startup-only host I/O
diagnostics. The file is created exclusively, flushed after each record, and
limited to 128 MiB; a `truncated` record means the capture is incomplete.
If the file cannot be created or written, a warning is logged and tracing
stops; inference continues. Disabled mode adds no file I/O or device
synchronization. Recording changes host timing, so use separate
uninstrumented runs for performance comparisons.

Tensor records contain names, buffer usage, handler request lengths and known
completed host `memcpy` calls. Repack internals are unmeasured (`null`), except
for the explicitly identified output staging copy in the 2D get handler.
CPU-only copies, buffer-clear `memset` and physical DMA/DRAM traffic are outside
this capture. Initialization and lazy weight loads are included; buffer usage
and application lifecycle markers are needed to separate them from inference.

When a batch has no response for `GGML_HEXAGON_DIAG_WAIT` seconds (default 10,
`0` turns it off), the backend asks the DSP where its main thread is and logs a
warning (and a `dsp_diag` trace record) every that many seconds until the
batch completes: the phase and how long it has been in it, the batch and op,
VTCM acquire in progress, release requests and in-op yields so far, and the
state of the worker and HMX queues, and the queue errors the DSP main thread
has seen. It is a separate FastRPC call, so it answers while the main thread
is stuck. With the I/O trace on, the same state is recorded each time a
backend is freed (`dsp_diag_free`, e.g. when a llama context is freed) and when
the session is released (`dsp_diag_release`; a process normally exits without
releasing its sessions, so use `dsp_diag_free` for the totals of a run). The
words are listed at `htp_iface_diag()` in `htp/main.c`.

With the profiler on, each `profile-op` line ends with `yields N`: how often
that op gave VTCM/HMX away because another client asked. `scripts/op-budget.py`
sums them per op group, and `--min-yields OP=N` checks that a run really
released inside the named ops.

On v73 with in-op yields, an F16 `PAD` with all padding widths zero can
still pack a strided view. When the two inner dimensions are dense and the
copy fits the DMA layout checks, the DSP transfers up to 512 KiB at a time.
It completes each transfer before checking for a release request. The host
profile still shows the original PAD plan.

On v73 with in-op yields, `GELU_ERF` with F16 input and output checks
for release requests after roughly 512 KiB of input. Each round handles
whole rows across the workers. At width 1,024 with four workers this
gives 256 rows per round. The arithmetic and VTCM allocation stay the same.

On v73 with in-op yields, pipelined W8A8 matrix products whose first
weight is Q8_0 can release VTCM before starting the first HMX task.
During the first attempt, each worker checks for a release request
after receiving a four-row input step. It drains any prefetched input
and auxiliary data before stopping. The coordinator waits for all
workers, drains any prefetched weight, then yields and packs the input
again on reacquisition. Each row block can take this early exit only
once. Further requests use the normal chunk boundaries.

For `FLASH_ATTN_EXT`, the kernel label, `vtcm` (bytes), `plan_bc` (KV columns
per block) and `plan_blocks` describe the host plan. During decode the DSP
can process several KV heads together and choose a different block width.
When that path runs, `dsp_mh_bc`, `dsp_mh_blocks` and `dsp_mh_vtcm` report
its chosen width, block count before mask skipping and scratch layout size
in bytes for the current query rows. These fields do not measure memory
traffic. The DSP omits them if the layout cannot fit the profile record.

The DSP main thread treats both QuRT's `QURT_ETIMEDOUT` (47, seen on v73
with two processes sharing a CDSP) and `AEE_EEXPIRED` as timeouts. A timeout,
an empty queue or a successful read clears the consecutive error count. A
successful peek alone leaves it unchanged. Each batch response carries the
error count and last code. When the count grows the host logs a warning and
a `dsp_queue_error` trace record.

The thread retries transient peek or read errors up to 1000 times with a 1 ms
delay. A permanent error or exhaustion of these retries sets fatal status
(`peek_failed` or `read_failed`) for the host. The thread can still answer
pending requests with a failure if the queue recovers. It parks for shutdown
on a permanent error during this phase or after 16 further retries.

When a batch stalls (`GGML_HEXAGON_DSP_STALL_MS`, default 60000 ms without
a response or progress), the host quarantines the session. The packaged
`ggml_backend_graph_compute` and `ggml_backend_sched_graph_compute` return
`GGML_STATUS_FAILED` on the call that detects a DSP failure during synchronization.
Asynchronous submission reports dispatch status. After synchronizing, check
`ggml_backend_hexagon_compute_status` for completion errors.

Host writes to quarantined allocations are rejected. Reads from failed
sessions or quarantined allocations fill the destination with `0xff`.
This includes ggml tensor copies with `GGML_HEXAGON_HOSTBUF=1`, even when
a peer holds the quarantined mapping. Direct application access through a
cached data pointer bypasses these checks. An independently built upstream
`ggml-base` lacks both the copy guards and the completion checks.

Queue records pair successful batch submissions with received DSP responses
(`HTP_STATUS_OK=1`). `batch_submit.queued_ops` counts published descriptors;
`graph_dispatch.queued_ops` counts enqueue attempts before queue fusion. These
are neither individual FastRPC invocation counts nor DSP execution durations.

Optional entry points, found with `ggml_backend_reg_get_proc_address()` on the
Hexagon registry:

| Name | Type | Returns |
|---|---|---|
| `ggml_backend_hexagon_compute_status` | `ggml_status (*)(ggml_backend_t)` | Current session status without waiting or making an RPC. Synchronize first to check completion. |
| `ggml_backend_hexagon_host_accessible` | `bool (*)(ggml_backend_buffer_t)` | Whether a host-visible allocation is still safe for direct access. Used by the adapted dispatcher before raw-pointer copies. |
| `ggml_backend_hexagon_copy_tensor` | `bool (*)(const ggml_tensor *, ggml_tensor *)` | Synchronized Hexagon-to-Hexagon tensor copy used by the adapted dispatcher so peer quarantines are checked after flushing both sessions and source errors propagate to the destination session. |
| `ggml_backend_hexagon_support_reason` | `const char * (*)(ggml_backend_dev_t, const ggml_tensor *)` | why `supports_op` rejects the op, from the same checks (below) |
| `ggml_backend_buffer_metadata_epoch` | `uint64_t (*)(ggml_backend_buffer_t)` | 1 for a Hexagon buffer, 0 otherwise. Constant since llama.cpp v1.0.0: tensor state is flag bits in the tensor, and nothing has to be initialized again after a buffer reset |
| `ggml_backend_buffer_metadata_count` | `size_t (*)(ggml_backend_buffer_t)` | 0 for a Hexagon buffer (no per-tensor metadata since llama.cpp v1.0.0), `SIZE_MAX` otherwise |
| `ggml_backend_hexagon_preempt_state` | `int (*)(ggml_backend_dev_t, htp_preempt_end_report *)` | `AEE_SUCCESS` (0) when `*out` is populated: snapshots current preemption mode, generation, failure/quarantine state, and live DSP stats into `*out` (`struct_size` must be set; defined in `htp/htp-preempt.h`) |
| `ggml_backend_hexagon_preempt_end` | `int (*)(ggml_backend_dev_t, htp_preempt_end_report *)` | `AEE_SUCCESS` (0) whenever `*out` is populated (including failed or quarantined ends; callers must check `out->clean_stop` and `out->state`), or `AEE_EITEMBUSY` while backends, buffers, events, comm contexts, or pending cross-device fence references are still in use (synchronize and free all backends before ending): drains in-flight batches, stops the session with a bounded wait, releases VTCM, and records host/DSP errors or quarantine details in `*out` |
| `ggml_backend_hexagon_preempt_stats` | `int (*)(ggml_backend_dev_t, uint32_t *, int)` | `AEE_SUCCESS` (0) on success: copies the `HTP_PREEMPT_STATS_WORDS` counter words from `htp_iface_preempt_stats` for the device session |

Support reasons: `supported`, `explicit_opfilter` (`GGML_HEXAGON_OPFILTER`),
`unsupported_op` (no kernel for the op), `max_vmem` (a tensor of the op does not
fit into the address space of a session), `op_budget` (estimated time over the
per-op budget, left to the CPU; MUL_MAT from the FLOP rate and src0 bytes, with
the measured rate of the kernel when src0 is not a weight, such as attention
keys; SOFT_MAX by element count, in builds without
`GGML_HEXAGON_HTP_YIELD_IN_OPS`, which otherwise runs it in rounds) and
`unknown` (the kernel parameter checks of the op reject it: a type, shape,
layout or VTCM size the kernels do not cover).

For `MUL_MAT_NX` and `MUL_MAT_ID_NX` without a yield point, the host adds
the time estimates of all weights using the selected fused kernel. If the
sum exceeds the budget, the host keeps the operations separate. Individually
eligible operations can still run on the HTP.

## Logits output reservation

The v73 FuSa build reserves one logits row for ordinary `llama-bench` prompt
and generation runs. Single-sequence `llama-completion` with default output
settings reserves two rows because classifier-free guidance can double
the sequence count during model initialization. This keeps
the input microbatch intact and reduces pressure on the 32-bit DMA address
space. One tensor can exceed the allocator's preferred chunk size. For example,
512 rows of 262,144 FP32 logits occupy 512 MiB before the guard page.
Embedding runs retain the upstream reservation. Applications using the llama API
can set `n_outputs_max` to the maximum number of rows they request per microbatch.
Allow enough rows for all requested logits, including those used for scoring.

## KV cache formats

Flash Attention accepts independently selected K and V caches in `f16`, `q8_0`,
`q4_0`, `q4_1`, `q5_0`, `q5_1`, and `iq4_nl`. Compressed rows are decoded directly
into HMX tiles, including the multi-head decode path; the HVX path and cache writes
are supported too. Quantized head dimensions must be multiples of 32.

```sh
./run.sh llama-completion -m model.gguf -ngl 99 -fa on -ctk q8_0 -ctv q4_0
# A tokenizer-compatible draft uses the same kernels and independent cache choices:
./run.sh llama-server -m target.gguf -md draft.gguf -ngl 99 -ngld 99 -fa on \
    --spec-type draft-simple -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q4_0
```

Both the common CLI and `llama-bench` accept `f8_e4m3` directly. The former
`GGML_HEXAGON_EXPERIMENTAL_FP8_KV` option remains a no-op for older build scripts.
FP8 uses the upstream saturating conversion, with maximum magnitude 448 and no
per-block scale.

The upstream graph applies Hadamard rotation to quantized K/V for eligible head
dimensions. FP8 is a floating-point type and does not trigger that rotation. This
is not full TurboQuant: there is no QJL residual correction or per-vector norm
side channel. Cache quality is model- and context-dependent; a low-bit V with a
higher-precision K is a candidate to evaluate, rather than a universal default.
The HVX attention path retains F16 logits; long KV or large query magnitudes can
exceed tight FP32-reference tolerances even with F16/Q8 caches. Prefer the default
HMX selection for the evaluated inference path and validate the intended workload.

Cache writes (SET_ROWS) are HVX kernels whose output equals upstream's
`quantize_row_*_ref` for finite inputs: codes near a rounding point are written by
the scalar reference, which is kept out of auto-vectorization (HVX float arithmetic
is qfloat, not IEEE). On v73 the low-bit caches run at about the speed of F16 in
prefill and decode.

`test-backend-ops-hex test -p kv_types` covers all ordered cache type pairs plus
cache writes, and `-p kv_grid` checks the writes for exact equality on inputs that
put half of the codes on a rounding point (the regular SET_ROWS tests accept one
code off by one). `test-backend-ops-hex perf -p kv_types` times decode, prefill
and cache writes per type pair. `GGML_HEXAGON_FA_SELECT=1` selects the HVX path; the
default `2` allows HMX. ISA simulator oracles are in `tests/htp/`
(`run-kv-sim.py --help`); `tests/htp/gen-kv-ctrl.py` regenerates the permutation
tables of the kernels.
`quant/eval_kv.py` compares saved F16 logits, PPL and KLD; `quant/eval_kv_tasks.py`
checks retrieval and draft acceptance. `quant/bench_kv.py` compares cache types in
forward/reverse order between F16 reference runs. The in-process adapters retain
one backend registry across cache pairs and call the pinned, unmodified Linux tool
shared libraries. Run them sequentially with an outer timeout; the exported C++
entry points are version-specific.

## Prefill matmul precision

Prefill matmuls (more than 4 rows) with Q4_0 and the other integer weight types run as W8A8 on
HMX, as upstream does: activations are quantized to 8 bits per row and 2048-column block.
Decode uses HVX and is the same in every mode. `GGML_HEXAGON_MM_SELECT` chooses:

| Value | Prefill matmuls |
|---|---|
| `3` (default) | W8A8 INT HMX, FP16 HMX where W8A8 does not apply (as upstream) |
| `2` | FP16 HMX |
| `1`, `0` | HVX, CPU |

W8A8 can rotate the operands with upstream's online block-32 FWHT, which lowers the quantization
error. `GGML_HEXAGON_MM_FWHT` chooses: `1` (default) for Q6_K, Q8_0 and F8_E4M3 weights only, `2`
for every W8A8 weight type, `0` off. With Q4_0 weights, set `2` when output quality matters more
than prefill speed. Measured on the v73 EVK with Q4_0 weights before the v1.2.0 import, when `1`
still meant every type (mean KL divergence of the logits against the CPU backend on Wikitext-2,
context 512, 32 chunks; `llama-bench` pp512 in tokens/s):

| Model | KLD off / on | pp512 off / on |
|---|---|---|
| Qwen3-0.6B | 0.0316 / 0.0155 | 3687 / 3374 |
| Qwen3.5-0.8B | 0.0157 / 0.0073 | 3370 / 3132 |
| LFM3-1.7B | 0.0258 / 0.0130 | 3251 / 2814 |
| Gemma-4-E2B | 0.0269 / 0.0123 | 3378 / 2964 |

On v73, Q8_0 weight conversion with FWHT uses one rounded, saturating shift per vector.
The shift rounds ties toward positive infinity, including negative ties. Run the v73 ISA
simulator with `tests/htp/run-scale-sim.py --q8-fwht` to compare tiles, sums and L1 norms
against the generic conversion.

## Flash attention with Q8_0 caches

With K and V both Q8_0, flash attention can run as W8A8 on HMX (queries and probabilities quantized to 8
bits) or on FP16 HMX with the Q8_0 rows decoded straight into the tiles. On v73 the default is FP16
HMX (`GGML_HEXAGON_FA_SELECT=2`); `3` selects W8A8 as upstream does with one HTP session. Decode does
not use W8A8 in either mode. With `2`, decode with Q8_0 or mixed caches (for example K Q8_0, V Q5_0)
chooses between HMX and HVX by the same rules as an F16 cache; with `3` it stays on HVX. On the EVK
this raised tg32 at depth 12288 from 7.7 to 14.1 tokens/s (Qwen3-0.6B, Q8_0 cache) and from 5.9 to
14.5 (K Q8_0, V Q5_0).

Measured on the v73 EVK (Q4_0 weights; mean KL divergence of the logits against the CPU backend with
an F16 cache on Wikitext-2, context 4096, 4 chunks; `llama-bench` pp512 at depth 4096 in tokens/s):

| Model | KLD F16 cache | KLD Q8_0 `3` / `2` | pp512 at depth 4096 `3` / `2` |
|---|---|---|---|
| Qwen3-0.6B | 0.0301 | 0.0403 / 0.0320 | 629 / 1174 |
| Qwen3.5-0.8B | 0.0165 | 0.0180 / 0.0166 | 2030 / 2502 |
| Gemma-4-E2B | 0.0271 | 0.0305 / 0.0275 | 2048 / 2479 |
| Llama-3.2-1B | 0.0101 | 0.0131 / 0.0104 | 607 / 1196 |
| LFM3-1.7B | 0.0212 | 0.0248 / 0.0224 | 1428 / 2173 |

## Speech recognition

`GGML_HEXAGON_ASR=ON` (the `arm64-oe-linux-v73-fusa-asr` preset) also builds
[NeMo-Speech.cpp v0.4.0](https://github.com/NVIDIA/NeMo-Speech.cpp/tree/v0.4.0) streaming speech
recognition with its encoder on the HTP. NeMo-Speech.cpp is a pinned, unmodified
submodule like llama.cpp: configure exports it into the build directory and
applies `asr/patches/*.patch`.

| Patch | Changes |
|---|---|
| `0001-hexagon-asr-build` | `NEMO_SPEECH_HEXAGON_ASR` uses shared ggml libraries from the pinned llama.cpp with the same dispatcher checks and no in-tree Hexagon backend |
| `0002-runtime-hexagon-backend` | loads `libggml-hexagon.so` explicitly (`--backend hexagon`, `--backend-lib`), per-role tensor storage (upstream's zero-copy mmap binding only for static weights, on buffer types that accept host memory, so not on the HTP), explicit CPU placement of named nodes, tensors bound outside the graph allocator kept valid across buffer resets (`ggml_backend_buffer_metadata_epoch`), and an optional schedule trace (`NEMO_SPEECH_SCHEDULE_TRACE`) with each node's backend and `ggml_backend_hexagon_support_reason` |
| `0003-asr-backend-placement` | CLI and C API options for the backend, front end, position encoding and decoder placement |
| `0004-asr-backend-tests` | `test_backend_storage` (storage roles, partial quantized uploads, graph reuse, support reasons), an RNNT stage replay test and a frontend selection test |
| `0005-asr-http-demo` | admission control and revision metadata for the optional HTTP/WebSocket server |

NeMo is built as a separate CMake project with its own shared ggml (CPU backend
linked in) from the same llama.cpp submodule, and SentencePiece is built from
source at the commit NeMo pins, unless `GGML_HEXAGON_ASR_SENTENCEPIECE_LIB` and
`GGML_HEXAGON_ASR_SENTENCEPIECE_INCLUDE_DIR` name a static library for the target
(the build otherwise needs network access). With `GGML_HEXAGON_ASR_HTTP=ON`,
the build also fetches the cpp-httplib revision pinned by NeMo.

On Hexagon, log-mel extraction defaults to the CPU. To select HTP log-mel,
pass `--frontend backend` to `nemo-speech transcribe` and leave
`--fe-backend` at its default (`gpu`). Setting `--fe-backend gpu` alone
keeps the Hexagon CPU default. Either `--frontend cpu` or `--fe-backend cpu`
forces CPU extraction. Invalid `--fe-backend` values are rejected even when
the frontend runs on the CPU.

On native Linux, configure the [stub build](#testing) with
`-DGGML_HEXAGON_HTP_ARCHS=v73` and `-DGGML_HEXAGON_ASR=ON`, build the
`asr` target and run `ctest --test-dir <build> -R '^hexagon-asr-frontend$'`.
This test checks the log-mel selector directly, including the Hexagon
default and invalid settings. It skips CLI parsing and graph execution.

```sh
cmake --preset arm64-oe-linux-v73-fusa-asr -B build
cmake --build build -j
scripts/package.sh --split build pkg
pkg/run-asr.sh nemotron-3.5-asr-streaming-0.6b.q8_0.gguf input.wav --language ja-JP --json
ASR_DEVICE=HTP1 pkg/run-asr.sh ...    # the encoder on the second CDSP
```

NeMo's own ggml libraries go to `nemo-speech/` with `nemo-speech` (flat
package), or to `lib/nemo-speech/` with `nemo-speech` in `bin/` (`--split`): the
ggml of the llama.cpp tools loads its backends as modules, NeMo's has the CPU
backend linked in, under the same library names. Both load the same
`libggml-hexagon.so` and skels. `--asr` makes a flat package with speech
recognition only.

Separate processes can use the HTP at the same time, each with its own DSP
session: for example a llama.cpp tool on `HTP0` and `ASR_DEVICE=HTP1`, or both on
one CDSP, where the sessions hand VTCM and HMX to each other at op boundaries
through the DSP resource manager, as they do for the firmware's self-test.
To move the NeMo pin, update the submodule and move the patches with
`scripts/rebase-patches.sh` (or `scripts/llama-release.sh import ... --nemo <rev>`),
then rerun `test_backend_storage` and recognition on the target.

## SenseVoice

`GGML_HEXAGON_SENSEVOICE=ON` builds the official llama.cpp implementation from
[QwenAudio/SenseVoice](https://github.com/QwenAudio/SenseVoice), pinned as the
unmodified `SenseVoice/` submodule. Like NeMo, configure exports the source into
the build directory and applies `sensevoice/patches/*.patch`. The runtime uses
the same pinned llama.cpp/ggml as the backend, with private shared libraries.

```sh
git submodule update --init llama.cpp SenseVoice
cmake --preset arm64-oe-linux-v73-fusa-sensevoice -B build
cmake --build build -j
scripts/package.sh --split build pkg
pkg/run-sensevoice.sh sensevoice-small-f16.gguf input.wav --threads 8
SENSEVOICE_DEVICE=HTP1 pkg/run-sensevoice.sh sensevoice-small-f16.gguf input.wav
pkg/run.sh llama-funasr-sensevoice -m sensevoice-small-f16.gguf -a input.wav --backend cpu
```

The wrapper explicitly loads the packaged `libggml-hexagon.so`; unavailable HTP
libraries or devices fail with an error. `--trace-schedule` prints each graph
node's backend and rejection reason. All weights except the query embeddings
have persistent HTP storage across segments, and the encoder and CTC head run
on HTP as one graph split, within the backend's shape and FuSa operation-budget
checks. Audio preprocessing, query embeddings and optional VAD use the CPU.
F16 query embeddings are converted to float instead of being read as F32.

With HTP, attention uses flash attention with F16 keys and values: it releases
VTCM between output blocks, so the segment length is not bounded by the FuSa
self-test period, and the scores (segment length squared) are never stored.
The CTC head computes the best token of each frame in chunks of 256 frames, so
its logits (25055 per frame) are not kept for the whole segment either.
On the CPU (`--backend cpu`) the graph and results are those of the upstream
implementation.

The default flat package keeps SenseVoice and its ggml libraries in
`sensevoice/`; `--split` puts executables in `bin/` and private libraries in
`lib/sensevoice/`. `scripts/package.sh --sensevoice build pkg` creates a flat
SenseVoice-only package. All layouts include `run-sensevoice.sh`, source pins,
patch hashes and third-party licenses, and reuse the host backend and skels
from the same build. Both speech runtimes may be enabled together.

CPU validation needs no Hexagon SDK or downloaded model. Native CTest runs
the upstream VAD frame and query embedding tests alongside the backend,
CLI help and JSON tests. The backend test checks persistent weights across
graph shapes and compares both the upstream and flash attention graphs
with a direct computation on the CPU.
The Python test uses a small deterministic model and an independent NumPy
SAN-M/CTC implementation to check F32 and F16 query embeddings. At 16 kHz,
399 samples yield an empty result and 400 samples supply the first complete
25 ms window. With `--server`, the test compares REST and WebSocket results
for both inputs with the CLI and checks cancellation, reconnection and the
HTTP 503 response while a session is active. Packaging tests cover all three
layouts and argument and library routing.

```sh
git submodule update --init llama.cpp SenseVoice NeMo-Speech.cpp
cmake -S sensevoice -B build-sensevoice-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HEXAGON_SENSEVOICE_HTTP=ON
cmake --build build-sensevoice-cpu -j 2
ctest --test-dir build-sensevoice-cpu/sensevoice-build --output-on-failure --no-tests=error
# CI uses numpy 1.26.4, PyYAML 6.0.2 and websocket-client 1.8.0.
bin=build-sensevoice-cpu/sensevoice-build/bin
python3 sensevoice/tests/test_cli.py --binary "$bin/llama-funasr-sensevoice" --llama llama.cpp --server "$bin/sensevoice-server"
python3 sensevoice/tests/test_package.py
```

For CLI-only validation, omit the HTTP option and `--server`. Only the server
needs the JSON implementation from `NeMo-Speech.cpp` and only its Python
test needs `websocket-client`.

CI builds the Android/Linux ARM64 integration and runs these CPU tests. HTP
execution and real speech accuracy still require validation on the target:
compare `--ids` output with CPU for the same model and audio, inspect
`--trace-schedule`, and repeat with different segment lengths and `--vad`.

## Busy-waiting response reads

Some FastRPC kernel drivers (seen on the FuSa board's guest) leave a DSP signal
that arrives before the host starts waiting in the signaled state. From then on
every blocking `dspqueue_read()` on that queue spins on a CPU core until the
response arrives, for the rest of the queue's life; results stay correct. The
backend measures the thread CPU time of its blocking response reads and, once
they turn out to be spinning, re-creates the session's dspqueue at the next
point with no batches outstanding. The DSP side switches to the new queue and
keeps VTCM, HMX, mappings and threads. `GGML_HEXAGON_QRECOVER=0` turns this off.

`GGML_HEXAGON_OPPOLL=2` avoids blocking waits altogether: it polls without
blocking, spins for up to 100 microseconds per batch response and then sleeps
50 microseconds after each empty read. The sleep can add latency (about 2 ms
per wait on the FuSa board's guest).

## Autonomous preemption (opt-in)

`-DGGML_HEXAGON_AUTOPREEMPT=ON` (default `OFF`) builds the v73 autonomous
preemption runtime using the SDK's CRM VTCM-backup, thread-registration, and
HMX `lock3`/`unlock3` APIs. Non-v73 skels (`v75`/`v79`/`v81`/`v85`) build
unchanged with zero `crm_*` imports; on v73, configuring with
`-DGGML_HEXAGON_AUTOPREEMPT=ON` fails at CMake configure time if the SDK
lacks the required `HAP_compute_res.h` symbols.

Both modes require an exact match between the selected skel, its compiled
target and the architecture reported by QuRT on each DSP. The host selects
only targets listed in `GGML_HEXAGON_HTP_ARCHS`. A FastRPC query error or a
conflicting `ARCH_VER` prevents initialization. Some drivers report zero on
success. In that case a single-target build tries its only skel. For a
multi-target build, set `GGML_HEXAGON_ARCH` to a built target such as `v73`.
This setting cannot override a known mismatch.

- `GGML_HEXAGON_AUTOPREEMPT`: unset or `0` (default, cooperative VTCM yield)
  or `1` (forced preemption). This project builds forced support into the
  v73 skel only. The skel rejects forced mode at configuration time if
  support was omitted or the firmware lacks the required CRM APIs or
  capabilities.
- `GGML_HEXAGON_DSP_STALL_MS`: bounded response/stall timeout in milliseconds
  (default `60000`) before the host quarantines an unresponsive session.
- `GGML_HEXAGON_BATCH_LOG=<path>`: optional per-batch structured diagnostic
  log for preemption latency and error investigation.

## Quantization recipe (AutoRound GGUF)

[`recipes/autoround-gguf/`](recipes/autoround-gguf/README.md) builds `Q4_0` and `Q4_K_M` GGUFs with Intel AutoRound from calibration data that the target model generates itself (`gen_self_calib.py`, `make_calib.py`, `quantize.sh`), and shows how to check them on HTP v73. On five 1B–3B models, AutoRound `Q4_0` has a 35.8–62.7% lower WikiText-2 KLD than `imatrix` `Q4_0` from the same calibration text and 35.2–57.8% lower than four public `Q4_0` releases, at `Q4_0` speed; `Q4_K_M` remains more accurate. Measurements are in [`recipes/autoround-gguf/BENCHMARKS.md`](recipes/autoround-gguf/BENCHMARKS.md).

## Relation to upstream

The backend sources start from upstream `ggml/src/ggml-hexagon/`. The
`vendor` branch holds unmodified upstream snapshots; `main` merges them
and carries the changes for this target. `VENDOR.md` lists the imported
upstream commits and the steps to import a newer one
(`scripts/llama-release.sh import`): update `vendor` with
`scripts/vendor-update.sh`, merge it, move the submodule to the same commit,
move the patch series with `scripts/rebase-patches.sh`, review the ops the HTP
newly takes, then build all presets and run the device tests before committing.

## License

MIT, see [LICENSE](LICENSE). The backend is derived from llama.cpp /
ggml by the ggml authors. Its handling of failed buffer mappings and of
`tensor->extra` is adapted in part from [GenieX](https://github.com/qualcomm/GenieX),
under the BSD 3-Clause license in [licenses/GenieX-LICENSE](licenses/GenieX-LICENSE).

`asr/patches/` modify NeMo-Speech.cpp and are under its Apache License 2.0.
Packages made by `scripts/package.sh` carry the licenses of their contents in
`licenses/`.
