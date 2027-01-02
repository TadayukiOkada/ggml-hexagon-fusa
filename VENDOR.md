# Upstream imports

`ggml/src/ggml-hexagon/` and `ggml/include/ggml-hexagon.h` come from
[llama.cpp](https://github.com/ggml-org/llama.cpp). The `vendor` branch
holds the unmodified upstream files; `main` merges it. The `llama.cpp`
submodule always points at the same commit as the latest import.

The main build and the two speech runtimes apply `cmake/ggml-backend.cmake`
to a build-tree copy of `ggml-backend.cpp`. When updating the pin, check the
host buffer and synchronous compute hooks against the upstream dispatcher.
The adapter requires a single match for each hook and leaves the ggml ABI intact.

To import a newer upstream release (and new NeMo-Speech.cpp / SenseVoice pins):

```sh
scripts/llama-release.sh import v1.0.0 ../ggml-hexagon-fusa-import <work dir> [--nemo v0.3.0] [--sensevoice <rev>]
# a conflict stops it (merge in the worktree, or a patch series in <work dir>/rebase-*/repo):
# resolve, then run the same command again until it prints "import ready"
scripts/release-build.sh <out dir>             # in the worktree: every local build and CPU check
# device regression: scripts/target-suite.sh on the targets, scripts/verdict.py on the results
# then commit the pins, the patch series and a row below
```

`import` runs `scripts/vendor-update.sh`, merges `vendor` into `import/llama-<tag>` without
squashing, moves the pins, and moves `tests/patches/`, `asr/patches/` and `sensevoice/patches/`
with `scripts/rebase-patches.sh` (which checks that each series still adds and removes the same
lines and keeps its braces balanced). Its `review-ops` step lists the ops the HTP newly takes and
whether the op budget (`htp-budget.cpp`) or a yield point covers each: on functional-safety
firmware an op that holds VTCM/HMX past the self-test period stops the DSP.

| Date | llama.cpp commit | Notes |
|---|---|---|
| 2026-10-09 | `3d65c90d0` | Initial import |
| 2026-10-26 | `caa8191df` | Upstream rebuilt the host side (`htp-fusion`/`htp-kparams`/`htp-repack`/`htp-opnode`); main's commits ported on top in order, each with a "Port to llama.cpp caa8191df" note. Op budget moved to `htp-budget.cpp`. Merge without squashing, so the vendor merge stays the merge-base |
| 2026-10-27 | `7aca0d2ea` | `GGML_HEXAGON_VTCM_SIZE`; one conflict |
| 2026-10-28 | `8642541b2` (v0.8.0) | Hexagon backend unchanged from `7aca0d2ea`; only the llama.cpp submodule pin changes, no vendor merge needed |
| 2026-11-04 | `cd959bae9` (v0.9.0) | New HTP ops CONV_2D, CONV_2D_DW, UPSCALE, TOP_K_MASK, LIGHTNING_INDEXER, DSV4_HC_PRE/POST and a tiled transposed copy. CONV_2D_DW and the transposed copy release VTCM between rounds; the others are in the op budget, fitted to one shape each on v73 with margin (LIGHTNING_INDEXER took 38 ms at 64 heads x 16k keys, so large ones stay on the CPU). IM2COL keeps its rounds on upstream's block split and gains the KH = 1 gather path. NeMo-Speech.cpp moves to v0.3.0 (`20999cc`) |
| 2026-11-13 | `b1b770d90` (v1.0.0) | Upstream counts threads and HVX contexts apart (`n_threads`/`n_hvx`, `htp_thread_t`, `ctx->hvx_queue`), keeps tensor state as flag bits in `tensor->extra` and tiles weights in place when a graph first uses them, fuses the post-norm residual (`RMS_NORM_MUL_ADD`), adds Q5_0/Q5_1 weights, CONV_3D and an absolute skel path. 28 conflicts; decisions in "v1.0.0 import" below |
| 2026-11-14 | `c6c0ec6d5` | Four upstream changes after v1.0.0: buffer allocation and mapping rework (#32144), SSM_SCAN (#31921), IQ2_XXS and NVFP4 weights (#31954), the unmasked FA tail fix (#32243). Four conflicts: mapping follows upstream's `mmap_buffers` (the foreign-buffer check moved to `enqueue_op`); the IQ2_XXS decode table goes through `hmx_mm_2d_vtcm_setup`, so it is copied again after VTCM is released inside the op; `hmx_mm_nx_2d_f32` takes upstream's `rows_per_chunk` and keeps the single output of the fused GLU; `op_matmul_nx_impl` keeps both sides. SSM_SCAN stays on the CPU under the op budget (no release point, not timed on v73). One break merged without a conflict: upstream's `src2_bytes` truncation shrank the VTCM staging area of a streamed src2 (fixed in `ce00b99`). Fused GLU is not applied to tiled F16 weights (`94da20a`) |
| 2026-11-26 | `171527522` (v1.1.0) | Upstream ggml-hexagon 2.0 foundation: INT-HMX W8A8 matmul and flash attention, automatic F32-to-F16 graph lowering (`htp-lower.cpp`), generic DMA pipelines (`dma-proxy.[ch]`), 32x4 weight tiling, new `work-queue.c` (`htp-dcache.[ch]` removed), `HTP_FUSE_MUL_MAT_NX_GLU`, `HTP_FUSE_GDN_STATE`, and `TIMESTEP_EMBEDDING`. 30 conflicts; decisions in "v1.1.0 import" below |
| 2026-12-04 | `1579b0254` (v1.1.1) | Two vendor merges: `58bd04a05` (fused weight/activation scales of `ggml_mul_mat_ext`, FA bias, `matmul-ops.c` split into `matmul-hmx-f16.c` / `matmul-hmx-w8a8.c` / `matmul-hvx.c`, online FWHT for W8A8, F8_E4M3 weights, IQ2 gather) and `1579b0254` (conv2d_dw in `conv2d-dw-ops.c` with a 5x5 kernel, CONV_2D/CONV_3D Cin chunking). 15 conflicts in the first, one in the second; decisions in "v1.1.1 import" below |
| 2026-12-16 | `7b923e60a` (v1.2.0) | Upstream `v1.2.0` (391 commits): fused `HTP_FUSE_RMS_NORM_MUL_GLU` and `HTP_FUSE_SSM_CONV_L2_NORM`, `DSV4_HC_COMB`, `HTP_MM_KERNEL_HVX_SMALLK`, `htp_lower_graph` `rid` optimization (`#34516`), flat K-padding (`#34144`), FP16 HMX Q8_0 KV dequant+interleave (`#33741`), `GGML_HEXAGON_MM_FWHT=1` default (`#33581`), FA indexed bias + `tile_cmask` + HVX O-norm, and `GGML_HEXAGON_STUB` host support. 17 conflicts; decisions in "v1.2.0 import" below |
| 2026-12-31 | `f1abd29bc` (v1.3.0) | Upstream `v1.3.0` (497 commits; 4 Hexagon commits, 0 new HTP ops): `dspqueue_peek` retry/timeout handling (`#34637`), Hexagon toolchain manifest validation (`#34965`), GDN F16 output widening multiply (`#34902`), permuted `src0`/`dst` in binary ops (`#35758`), and upstream `tests/test-backend-ops` split (`#35075`). 2 conflicts; decisions in "v1.3.0 import" below |

Upstream fixes taken into `main` ahead of an import. When an import brings
the commit, its test patch no longer applies (configure stops): delete it.

| Upstream commit | In `main` as | Test patch to delete at the import |
|---|---|---|

The DSP side includes a few ggml headers by paths relative to
`ggml/src/ggml-hexagon/htp`. They are symlinks into the submodule
(`ggml/src/ggml-common.h`, `ggml/src/ggml-impl.h`, `ggml/include/ggml.h`,
`ggml/include/gguf.h`), so they always match the pinned llama.cpp.

## SenseVoice runtime

`SenseVoice/` pins QwenAudio/SenseVoice at [v2026.12.27](https://github.com/QwenAudio/SenseVoice/releases/tag/v2026.12.27)
(`4b6dcb6793b756d56de7b5d092535d0a9725d682`). Its official `runtime/llama.cpp`
implementation is exported and patched by `sensevoice/CMakeLists.txt`, without
changing the submodule. It uses this repository's pinned llama.cpp/ggml instead
of downloading another revision. When updating the SenseVoice pin, refresh
`sensevoice/patches/`, run the CPU reference and packaging tests documented in
README.md, then validate recognition and schedule placement on the target HTP.

- Use upstream's `funasr_vad_impl::num_frames` in the shared runtime so the
  encoder and VAD both require a complete 400-sample window at 16 kHz.
- Keep `funasr::embedding_row` for F16 and F32 query embeddings. It checks
  the shape and token index and reads rows through the ggml backend API.
- The optional server uses the patched runtime and the bundled `httplib.h`.
  The header still identifies itself as 0.53.0 and now includes the WebSocket
  read mutex backported from 0.62. The CPU CI job checks REST and WebSocket
  responses against the CLI using the same generated models.

## v1.0.0 import: what was kept, replaced and removed

| Local change | Upstream v1.0.0 | Decision |
|---|---|---|
| Rounds that release VTCM/HMX on request inside long ops, the op budget, yield between ops | none | Kept, with upstream's names. `CONV_3D` (new on the HTP) is in the op budget at the CONV_2D rate, not timed on v73 |
| Per-tensor metadata: pool reused after a buffer reset, views sharing the metadata of their source, covered ranges of a multipart weight upload | No per-tensor metadata: flag bits in `tensor->extra`, weights tiled at graph time | Removed. `ggml_backend_buffer_metadata_count` / `_epoch` answer 0 / 1 for a Hexagon buffer; they can go once `asr/patches` stop asking |
| Write to a weight that is already tiled | Copies standard blocks over the tiled layout | Kept as `ggml_hexagon_tensor_untile_for_write` (standard layout restored, tiled again by the next graph) |
| Residual ADD fused into RMS_NORM+MUL by a second pass over the rows | `HTP_OP_RMS_NORM_MUL_ADD`, one pass in HVX registers, broadcast weight only | Upstream's. The scalar MUL after the residual (`mul_src3`) rides on it |
| Count of matmuls taking an RMS_NORM+MUL output (norm absorbed into MUL_MAT_NX) | none | Kept, in host-only flag bits 8-15 |
| Fusions GLU into MUL_MAT_NX, norm into MUL_MAT_NX, norm into ROPE, logit softcap, GDN state rows | none | Kept. `GGML_HEXAGON_OPFUSION` bits moved to 20-25 (upstream took 13) |
| Q4_0 tile layout for vrmpy, Q8_0/low-bit KV kernels, multi-head decode, D-cache range table, GLU gate table | Q5_0/Q5_1 weight tiles and kernels next to them | Kept; upstream's Q5 kernels use the standard nibble layout and are untouched |
| Reject reasons of `supports_op` | `max_vmem` check | Both; new reason `max_vmem` |
| Host buffers off | On by default | Off up to v73 (`GGML_HEXAGON_HOSTBUF=1` turns them on); not measured on v73 |
| Build ID check, dspqueue recovery, DSP state query, I/O trace | none | Kept |

For the next import: upstream's renames were mechanical in every DSP file except `main.c`,
`work-queue.[ch]` and `htp-ctx.h`; the conflicts came from main's rounds sitting around the
`work_queue_run` calls and from the host files (`ggml-hexagon.cpp`, `htp-fusion.cpp`,
`htp-kparams.cpp`). The skel is now opened by absolute path first (the directory of
`libggml-hexagon.so` or `GGML_HEXAGON_LIBHTP_DIR`), then through the DSP search path.

## v1.1.0 import: what was kept, replaced and removed

| Local change | Upstream v1.1.0 (ggml-hexagon 2.0) | Decision |
|---|---|---|
| Rounds that release VTCM/HMX on request inside long ops (`HTP_YIELD_IN_OPS`), op budget (`htp-budget.cpp`), yield between ops | Generic DMA pipelines (`dma-proxy.[ch]`), INT-HMX W8A8 matmul/FA, new `work-queue.c` | Kept and re-integrated into 2.0 `matmul-ops.c` (pipelined/sync FP16 & INT-HMX paths, `dma_proxy_flush` inside `htp_vtcm_yield`), `flash-attn-ops.c`, `get-rows-ops.c`, `binary-ops.c`. Added `TIMESTEP_EMBEDDING`, `MUL_MAT_ID` budget, and GDN replay `n_pend` to `htp-budget.cpp` |
| Runtime LoRA fusion (`lora-ops.c`, `HTP_OP_MUL_MAT_LORA`, `HTP_OP_LORA_ADD`) | none | Kept and adapted to 2.0 (`hmx-mm-kernels-tiled-fp.h`, `hvx_flat_store_*_f32`, `resolve_fp16_output_col_chunk_fn`; skipped in `htp-lower.cpp` F32-to-F16 lowering) |
| Mixed/low-bit KV cache (`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`F8_E4M3`/`IQ4_NL`, `kv-cache-quant.h`, `hmx-kv-prep.h`, `hmx-q8-prep.h`) and multi-head decode (`fa_mh_run`) | W8A8 FA and `fa_phase_o_store` | Kept; `fa_mh_run` updated to 2.0 `fa_q_load_args_t` and `fa_phase_o_store` |
| Separable HVX bilinear `upscale-ops.c` | Basic upscale | Kept |
| Local `MUL_MAT_NX`+GLU fusion, GDN state-rows fusion, `htp-dcache.[ch]`, local Q4_0 tile layout, local `work-queue.c` | Upstream `HTP_FUSE_MUL_MAT_NX_GLU`, `HTP_FUSE_GDN_STATE`, 32x4 tiling, new `work-queue.c`, removed `htp-dcache.[ch]` | Replaced with upstream 2.0 implementations |
| Local small fusions (`NORM_MUL_MAT_NX`, `RMS_NORM_ROPE`, `RMS_NORM_MUL_ADD_MUL`, `MUL_MAT_POST`, compact-activation MTP kernels) | Automatic F32-to-F16 graph lowering (`htp-lower.cpp`), INT-HMX W8A8 | Removed for clean 2.0 adoption (revisit only if KPI regresses vs baseline) |
| none | `softplus` as `log(1 + exp(x))` (unary ops and `SSM_SCAN`) | New in this import: `hvx_vec_softplus_f32_inline` moved to `hvx-utils.h` as `max(x, 0) + log1p(exp(-|x|))` and used by both |
| none | `hvx_scale_offset_f16` in qf32 below v79 | New in this import: a scalar loop with exact F16/F32 conversion below v79 (`hvx-scale.h`); unary ops give F16 `SCALE` 4 MiB rounds instead of 32 MiB there |
| none | INT-HMX W8A8 rounding through the `0x4B400000` / `0x4B400080` qf32 magic bias, and post-GLU projections on F16 HMX by default | Upstream `ca123ba76` (after v1.1.0) backported: signed round-to-nearest (`hvx_vec_i32_from_qf32_rnd`, `hmx_qf32_to_i32_zp128`) on every generation. Below v81 the bias had rounded 0 to 1, so masked lanes leaked into the product. The fork's own rounding helper is gone; `hmx-fa-w8a8-kernels.h` keeps the split of the HMX deep load into 64 KiB ranges. The default `MM_SELECT=3` matches upstream's pure W8A8 (the W8A8+F16 hybrid `MM_SELECT=4` was later dropped in favor of upstream `GGML_HEXAGON_MM_FWHT=1`) |
| none | `htp_lower_graph` restarts its scan of the touched nodes after every expansion and solves every dirty node on each pass | Kept as the reference; the transactions run in `htp-lower-fast.inc` (included by `htp-lower.cpp`) with the same lowered roots and kernel params: only nodes whose roots changed or whose inputs may have become selected roots are visited, in upstream's order; solve results are reused; a transaction ends as soon as an unsolved node can no longer change (all its roots fixed, or no node that can still act is connected to it through lowerable roots, found with cuts in the node order). `GGML_HEXAGON_LOWER_VERIFY=1` runs upstream's loops too and aborts on any difference (`test-hexagon-lower`, `device-tests.sh --lower`); `GGML_HEXAGON_LOWER_FAST=0` runs upstream's loops alone. SenseVoice's 70-layer graph: 7 ms instead of 1.1 s |
| none | W8A8 flash attention for Q8_0 K/V by default; `FA_SELECT=2` only with more than one HTP session on v73 | `FA_SELECT=2` on v73 with any number of sessions (README "Flash attention with Q8_0 caches"): on the EVK FP16 HMX with the fork's Q8_0 decode into the tiles prefills 6-152% faster than W8A8 and keeps the KLD of an F16 cache (Qwen3-0.6B, context 4096: 0.0320 vs 0.0403) |
| Host buffers off up to v73, build ID check, dspqueue recovery, DSP state query, I/O trace, SWIV/SDK 5.5.7 | Host buffers on by default | Kept |

## v1.1.1 import: what was kept, replaced and added

| Local change | Upstream v1.1.1 | Decision |
|---|---|---|
| Release points inside the HMX matmuls (`HTP_YIELD_IN_OPS`) and between experts of MUL_MAT_ID | `matmul-ops.c` split into `matmul-hmx-f16.c`, `matmul-hmx-w8a8.c`, `matmul-hvx.c` with an `rt` struct and `_pipelined` / `_seq` variants per kernel | Moved into every F16 and W8A8 kernel (2D, NX-GLU, NX, MUL_MAT_ID; 36 points after the pipelined/seq split, the same places as before). After a release the kernels reload the column scales, IQ2 LUT, bias, the new weight scales and the fused RMS-norm weight, then restart from the next unfinished chunk |
| Zero-padded K for flat F16/F32 HMX weights | No padding on the 2D path | Kept (`pad_k`, DMA width `k_valid`, row tails zeroed after each transfer); batched and MUL_MAT_ID still refuse a K that is not a multiple of 32 on the host |
| Few-row HVX matmul, packed Q4_0 VTCM stride, batched flat DMA | none | Kept; the few-row path now applies the fused weight scales (`ffdf442`) |
| Runtime LoRA fusion | Fused weight scales on MUL_MAT (`src[2]`/`src[3]`) | LoRA uses the new HMX output helpers and the shared IQ2 unpack code; scaled MUL_MATs are not folded into LoRA (`fa373ac`), the LoRA kernels take no scale |
| `MM_SELECT=4` (W8A8 + F16 post-GLU) | Online block-32 FWHT for W8A8 (`GGML_HEXAGON_MM_FWHT=1`, off by default) | Dropped `MM_SELECT=4`; defaults match upstream (`MM_SELECT=3`, FWHT off). On v73 EVK (wikitext 512 x 32), `FWHT=1` beats `MM_SELECT=4` KLD on 3/4 models (Gemma 4 E2B `0.0123` vs `0.0179`, LFM3-1.7B `0.0130` vs `0.0173`, Qwen3-0.6B `0.0155` vs `0.0244`; Qwen3.5-0.8B `0.0073` vs `0.0054`) while cutting `MM3` KLD >50% |
| v73 multi-session default `MM_SELECT=2`, `FA_SELECT=2` on v73 | none | Dropped multi-session `MM_SELECT=2` default (on `HTP0,HTP1` split `MM3` is +27..+28% prefill with max probe latency 6.67 ms < 25 ms; on single-HTP ASR+LLM `MM3` is +15..+32% prefill with max 19.80 ms < 25 ms); kept `FA_SELECT=2` on v73 |
| CONV_2D_DW rounds | conv2d_dw moved to `conv2d-dw-ops.c`, new 5x5 DMA kernel | Rounds moved with it and added to the 5x5 kernel (plane rounds of about 2 MiB, no reload: each thread call sets up its own VTCM state) |
| Op budget | F8_E4M3 weights, scales, `MUL_ID`; CONV_2D cost-based tile solver | No new op (`review-ops`). On the EVK every F8_E4M3 matmul case that the HTP takes passed (121, 136 left to the CPU); the longest took 19.3 ms (a batch of 1536 small matrices), under the 25 ms budget. CONV_2D keeps its rate of 0.6 TFLOP/s for the whole op |
| `ca123ba76` backport | In this import | `hmx-mm-w8a8-kernels.h` and `hmx-w8a8-utils.h` match upstream again; `hmx-fa-w8a8-kernels.h` keeps the split of the HMX deep load into 64 KiB ranges |
| Fast graph lowering (`htp-lower-fast.inc`) | `htp_lower_graph` no longer checks `is_selected_root` on input expansion | Updated `htp-lower-fast.inc` to expand every unlowered lowerable input and output root directly and removed the now-dead waiting/cut-tree state; added `pinned_unselected_input` to `tests/test-hexagon-lower.cpp` |

For the next import: check every new upstream DSP path against `htp-budget.cpp` and the yield points
(`review-ops`); upstream's HVX flash attention split over KV blocks (`can_split_kv`, decode) has no
yield point and no budget entry yet. The W8A8 deep load at an odd column-tile count (`n_col_tiles & 1`
in `hmx-mm-w8a8-kernels.h`) passes up to 64 tiles in one instruction, where the FA path splits at 32;
tested on the device by `tests/patches/0027` (N/32 odd, K 2048 to 8192). Grep new kernels for
qf32 magic-bias rounding (`0x4B400000`): it is wrong below v81. The fork's changes to
`htp-lower.cpp` are the LoRA exclusion in `can_lower`, the exclusion of roots written in place over an
F32 input that cannot be lowered (in `can_lower`; Gemma 4 `inp_scaled` since v1.1.1 rolled back the
lowering of the residual stream), and the fork's LoRA and Gemma 4 F32 in-place
exclusions inside `can_lower_rid`: after a change to `htp_lower_graph` or the
solvers, run `test-hexagon-lower` and the kit models. `htp_fuse_gdn_state_moved` (`htp-fusion.cpp`, fork) fuses the GDN state
gather of a new sequence, which llama.cpp `7b74cb92d` moves into the cell with a CPY; check it still
fires (`GATED_DELTA_NET+GET_ROWS+CPY+CPY` in a Qwen3.5 prefill profile) when upstream changes the
recurrent-state graph. Below v79, `hvx_scale_offset_f16` (`hvx-scale.h`, fork) computes offset +0 and scale
exponents 25..237 exactly in integer HVX and keeps the scalar loop for the rest; upstream's qf32 path is
inexact there (and turns inf into NaN). Keep the fork's version unless upstream's becomes exact, and run
`tests/htp/run-scale-sim.py` (v73 simulator, numpy golden) after any change to it.
F32 `SCALE` of up to 512 elements takes an IEEE scalar loop below v79 (`htp-v73-scale.h`, fork, one hook in
`scale_f32`): qf32 lands just below integers, and the cast to I32 that llama.cpp puts after it for the rollback
slots of the recurrent state then truncates to the slot before. Larger tensors (above 512 elements) and pre-v79
F32 `ADD`/`SUB`/`MUL` remain on HVX `qf32` for throughput. `SCALE_I32` in `test-backend-ops-hex` and
`tests/htp/run-scale-sim.py --f32` (v73 simulator IEEE edge-case check) check it.
The logit softcap of flash attention (four calls in `flash-attn-ops.c`) and the F16 `TANH` op (two calls and the
pair function of the SCALE fusion in `unary-ops.c`) use `htp_v73_tanh_f16` (`htp-v73-tanh.h`, fork) on v73 instead
of `hvx_vec_tanh_f16` (the pair function: instead of the F16 sigmoid), whose `2 * sigmoid(2x) - 1` cancels around 0;
a softcap then multiplies the error. Check it
with `tests/htp/run-scale-sim.py --tanh-f16` (v73 simulator, all F16 inputs), the softcap 50 cases and the small
input `TANH` case of `0032-tanh-f16.patch`, and `UNARY_SCALE_FUSION`; drop it when `--tanh-f16` reports that
`hvx_vec_tanh_f16` would pass and the cases pass with it. F16 `GEGLU` still uses `hvx_vec_tanh_f16`.
The ROPE angle powers (`hvx_rope_init_theta_powers`, one hook in `rope-ops.c`) use `htp_v73_rope_theta_powers`
(`htp-v73-rope.h`, fork) below v79: upstream multiplies qf32 products by each other without rounding, which on v73
gives wrong angles for some pairs of dims and `freq_base`. Check it with `tests/htp/run-scale-sim.py --rope-powers`
(v73 simulator, the fork's function only) and the `freq_base` cases of `0034-rope-freq-base-iq2-pair.patch` on a
device; drop it when those cases pass in a build without the hook.
The F16 result of `GATED_DELTA_NET` on HMX (`gdn_hvx_phase5`, one hook in `gated-delta-net-ops.c`) uses
`htp_v73_gdn_store_out_f16` (`htp-v73-gdn.h`, fork) below v79: upstream adds and scales in qf16, which flushes
values below 2^-14 and cost Qwen3.5-0.8B 1 to 3 % of perplexity on v73. Check it with `tests/htp/run-scale-sim.py
--gdn-out` (v73 simulator, the fork's function and a copy of upstream's arithmetic) and the `norm_mag` cases of
`0035-gdn-f16-result.patch` on a device; drop it when those cases pass in a build without the hook. The hook hides
upstream's F16 branch below v79: when a merge changes that branch, compare it with `htp-v73-gdn.h`.
`hmx_w8a8_mm_nx_2d` has to load the IQ2_XXS table (`iq2xxs_lut_copy`) before its first round, not only in
`hmx_w8a8_mm_nx_2d_vtcm_load` after a yield: the v1.2.0 merge lost that line, because the fork and upstream call it
by different names. The IQ2_XXS cases of the same patch check it; after a merge run the whole-graph tests, which
`0033-support-whole-graph.patch` puts on the list of `scripts/device-tests.sh`.
`htp_v73_lower_block_int_roots` (`htp-v73-lower.h`, one hook in `htp-lower.cpp`) keeps integer-derived F32 tensors
(`CPY` from `I32`/`I64`, `ARANGE`, and data-packing ops like `CONCAT`/`PAD`) out of F16 lowering so packed token IDs
above 2048 are not rounded or clamped (`test-hexagon-lower` checks it).
`htp_v73_set_rows_try_gather` (`htp/htp-v73-set-rows.h`, one hook in `set-rows-ops.c`) batches short-row rollback
snapshots into one 2D gather and one 1D write DMA per slot with `HTP_YIELD_IN_OPS` rounds
(`0029-set-rows-gather.patch` checks it).
`HTP_OP_ARANGE` (`htp/htp-v73-arange.h` + `htp/arange-ops.c`) executes `GGML_OP_ARANGE` on HTP (exact HVX
`Q6_Vsf_equals_Vw` for unit integer ramps, IEEE scalar for general `(start, step)`, with `HTP_YIELD_IN_OPS` rounds)
so recurrent rollback graphs stay in a single HTP batch instead of splitting to CPU per layer.

## v1.2.0 import: what was kept, replaced and added

| Local change | Upstream v1.2.0 | Decision |
|---|---|---|
| `GGML_HEXAGON_MM_FWHT=0` default | `GGML_HEXAGON_MM_FWHT=1` auto-default (`#33581`) | Adopted upstream's `FWHT=1` default; updated `tests/known-failures.txt` (`1e-2` for `MUL_MAT`/`MUL_MAT_ID` FWHT-1, `n>=5`) and `scripts/verdict.py --long` (`f88b130`) |
| Fork `pad_k` / `htp-lower-fast.inc` (`#34516` alternative) | Upstream flat K-padding (`weight_k_pad_bytes`, `#34144`), `htp_lower_graph` `rid` optimization (`#34516`) | Adopted `#34144` flat K-padding and `#34516` `rid` lowering (kept LoRA and Gemma 4 F32 in-place exclusions inside `can_lower_rid`; `htp-lower-fast.inc` retired; SenseVoice 70-layer T2 passed on EVK and SA8255P) |
| Fork `hmx-q8-prep.h` / `hmx-kv-prep.h` | Upstream FP16 HMX Q8_0 KV `fa_{k,v}_dequant_interleave_q8_0` (`#33741`) & HVX Q8_0 GQA prep (`#34650`) | Adopted `#33741` for aligned `(D % 128 == 0)` Q8_0 K/V and `#34650` `k_prep_fn`/`v_prep_fn`; kept `hmx-kv-prep.h` fallback for low-bit KV (`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`IQ4_NL`/`F8_E4M3`), `FA_SELECT=2` on v73, `fa_mh_run` (adapted to HVX O-norm, guarded by `bias_mode == HTP_FA_BIAS_NONE`), and `hmx-fa-w8a8-kernels.h` 64 KiB split |
| All 66 `htp_vtcm_yield` call sites + `HTP_YIELD_IN_OPS` | Upstream `_pipe`/`_seq` matmul refactor, `htp_mm_act_preop_load`, `fa_scan_active_blocks` `tile_cmask` + `fa_softmax_*` | Preserved all 66 `htp_vtcm_yield` call sites; guarded `*_vtcm_load` with `#ifdef HTP_YIELD_IN_OPS`; restored initial LUT/bias loads in `mm_2d`; propagated `s_deal` and `exp(0)==1.0` exact rescale into `fa_softmax_*` |
| PR #57 (`K3both` `tiled_vec_dot_q4_0_32x3`, `entry->nodes` graph cache, `tanh` unroll, `gdn_build_decay_rows`) | Upstream `#34650` packed HVX kernels, GDN `decay_a`-only | Kept all PR #57 items (`gdn_build_decay_rows(head->decay_a, head->g_f32)` re-applied); packed `htp_mm_kernel_params` (`vtcm_wtype`, `norm_glu_op`) into `reserved[3]` (`<= 128` B) |
| Op budget (`htp-budget.cpp`) | `DSV4_HC_COMB`, `HTP_MM_KERNEL_HVX_SMALLK`, `SSM_CONV` | Added `GGML_OP_DSV4_HC_COMB` (Sinkhorn `n_iter` x worker-blocks bound + `5.0e6` bytes/ms), `HTP_MM_KERNEL_HVX_SMALLK` (`20.0e6`, excluded from weight override), `GGML_OP_CONCAT` (`20.0e6` bytes/ms + per-plane estimate), and `GGML_OP_SSM_CONV` (`5.0e6` FLOP/ms & bytes/ms) to `htp-budget.cpp` |
| Stub build (`GGML_HEXAGON_STUB=ON`) | Upstream `GGML_HEXAGON_STUB` | Added `htp_iface_{build_id,requeue,diag,preempt_config,preempt_stats}` stubs, `AEE_EBADSTATE`, `GGML_HEXAGON_BUILD_ID="f.stub.ap0"`/`"f.stub.ap1"`, and x86_64 `_Float16` fallback |
| FA HVX/Q8_0 & unpacked Q4_0 (`1eaf7db`, `fe19e2b`) | Upstream FA Q8_0 K prep / `mask_row`, indexed bias & `q4_0` HVX tiled | Fixed FA Q8_0 K prep / `mask_row`, unpacked `q4_0` HVX tiled path, scalar IEEE FP32 `*io_s` update in `fa_hvx_scores_sfm_impl` to avoid v73 `qf32` subnormal (`0x00000001`), and disabled `FA_BLK_ZERO` zero-mask elision when `bias_mode != HTP_FA_BIAS_NONE` |
| LoRA HVX/HMX dispatch (`651e3c9`) | Upstream packed HVX tile layout (`htp_mm_hvx_use_packed_tiles`) | Updated `lora_init_tiled_vec_dot` to select `_packed` kernels via `htp_mm_hvx_use_packed_tiles` and use `htp_mm_hvx_aligned_tile_size` on host and DSP; added `IQ4_XS` aliases to LoRA HVX/HMX dispatch, guarded unknown HMX dequant types, and excluded `F8_E4M3` from LoRA fusion |
| Autonomous preemption (`GGML_HEXAGON_AUTOPREEMPT=ON`) | none | Opt-in v73 CRM autonomous preemption (VTCM backup, worker thread registration, HMX `lock3`/`unlock3`, preemption-safe FARF logging, bounded host/DSP quarantine); isolated in `htp-preempt-*.h` / `htp-fusa-preempt*.h` with minimal hooks in `main.c` and `ggml-hexagon.cpp`; non-v73 builds emit 0 `crm_*` imports |

## v1.3.0 import: what was kept, replaced and added

| Local change | Upstream v1.3.0 | Decision |
|---|---|---|
| `dspqueue_peek` `QURT_ETIMEDOUT` + quarantine error accounting (`htp/main.c`) | Transient retry up to 1000 errors, permanent exit on `AEE_EBADSTATE`/`AEE_EBADITEM`/`AEE_EBADPARM` (`#34637`) | Count consecutive peek and read errors together. Reset on timeout or successful read. Publish fatal status before leaving the main loop and bound retries while draining pending requests. Run `test_main_queue_failure`. |
| FuSa split SDK/tools (`HEXAGON_SDK_ROOT` / `GGML_HEXAGON_HTP_SDK_ROOT`) | `toolchain.json` + `toolchain.py` manifest validation (`#34965`) | Kept upstream `toolchain.{json,py}` unmodified on `vendor`; added `GGML_HEXAGON_VALIDATE_TOOLCHAIN` (defaults to `OFF` when `GGML_HEXAGON_FUSA=ON`, `ON` otherwise) so FuSa builds with older skel SDKs keep working while standard builds validate against the manifest |
| `htp_v73_gdn_store_out_f16` (`htp/htp-v73-gdn.h`) | `Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(...), vscale_hf))` (`#34902`) | Kept `htp-v73-gdn.h` below v79: v73 simulator (`run-scale-sim.py --gdn-out`) shows `#34902` fixes subnormal flush (`16.95% -> 0.00%` lost), but still leaves `133,628 / 524,288` non-nearest F16 values (max `1,450` ULP, cancellation NMSE `3.0e-4` vs fork's `4.5e-8` and `0` non-nearest, max `0.5` ULP) because `Q6_Vqf16_vadd_VhfVhf` truncates before the widening multiply |
| `fuse_mul_mat_add` (`htp-fusion.cpp`) | Permuted `src0`/`dst` in binary ops, stricter `htp_same_shape_and_layout` and `ggml_is_permuted(src2)` (`#35758`) | Adopted upstream's check (`src2->ne[0] != dst->ne[0]` is already checked immediately below); `review-ops` reports 0 newly mapped HTP ops |
| 37 monolithic `tests/patches/*.patch` against `tests/test-backend-ops.cpp` | `tests/test-backend-ops/` split by op group + `--check-groups` (`#35075`) | Reduced `tests/patches/` to 4 minimal patches (`0001-common-and-main`, `0002-repeat-view-weights`, `0003-mul-mat-add-col`, `0004-gdn-cache-norm-mag`) and moved all fork test structs/cases into `tests/hexagon-ops/{gemm,conv,attention,recurrent,fusion,other}.inc` (included via per-group wrappers); added `hexagon-backend-ops-groups` and `hexagon-backend-ops-groups-long` CTest targets (all 37,636 / 37,700 cases verified) |
| Local build gate (`scripts/release-build.sh`) | none | The defaults include `host` (STUB `AUTOPREEMPT=OFF`/`ON` + `--check-groups`) and `sim` (fast v73 ISA simulator suite) along with the four earlier stages |
| Recurrent graph fusion | Empty state copies can add uses, and changes in scheduler placement can make the SSM output partially overlap QKV | Discount dead empty chains in `htp-fusa-fusion.h`. For eligible v73 graphs, including a contiguous flat QKV projection reshaped across multiple sequences, `htp-v73-ssm.h` keeps the smaller normalized input live through the convolution via `add_alloc_dep`, including single-token decode. Keep the alias checks. Both `hexagon-ssm-alloc` tests cover 1 and 512 tokens and switching between one and two sequences. Recheck Qwen3.5 `tg128` and `pp512` after scheduler changes. |
| Cooperative v73 VTCM acquisition | Changes to queue visibility or mapping reuse can invalidate the pre-sync lookup | With yield between ops enabled, `htp-preempt-batch-start.h` probes local descriptor copies for reusable mappings. Revalidate after cache sync, release before remapping and handle stop before a pending yield or worker lock, including VTCM carried across batches. Keep deferred acquisition in forced mode. Run `hexagon-preempt-dsp` and check contention after batch or mapping changes. |
| 32-bit IOVA and logits reservation | The allocator can exceed the preferred chunk size for a single tensor. With 262,144 vocabulary entries, 512 FP32 rows take 512 MiB before the guard page. | Leave 4 KiB for the guard in the default compute and static chunk sizes. Reserve two logits rows to allow for classifier-free guidance in default single-sequence v73 completion via `cmake/v73-completion.cmake`. Recheck the last-token output assumption in `common_batch_get_one` on each import. Check the sequence multiplier in common_init_from_params. Run `test_v73_output_reservation` and `extra gemma2k` with the default microbatch. |
| FP8 time budget | F8_E4M3 can run on a tiled HVX kernel in both dense and expert matmuls | Use the same conservative rate for both. Sum all weights for NX fusion without a yield point, including when reusing a kernel. Run `test_fusion_and_fp8_budget` and `hexagon-mm-budget-*`. |

## NeMo-Speech.cpp v0.4.0 (`0ebf18b`)

- Keep the ASR patches on the exported tree. Use the configured llama.cpp
  source for its license and link the Hexagon loader against the platform's
  dynamic loading library even with `GGML_BACKEND_DL=OFF`.
- Validate upstream's `fe_backend` before applying the Hexagon CPU default.
  Run `hexagon-asr-frontend` for all 12 combinations of the frontend policy
  (unset, `cpu`, `backend`) and `fe_backend` (`gpu`, `cpu`, empty, invalid).
- On failure, restore the scheduler after synchronizing outstanding work
  and before cache eviction.
- Read the cpp-httplib gitlink from the same NeMo commit that is exported.
  Check HTTP and WebSocket recognition as well as CLI-only builds after
  moving the pin. Run `test_backend_storage` on the target and compare
  streaming transcripts on each available HTP.
