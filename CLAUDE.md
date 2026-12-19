# ggml-hexagon-fusa

Out-of-tree ggml Hexagon backend for HTP v73 on FuSa firmware. Public repository.

- Never commit board-specific information: build-tree paths, host names, adb serials, firmware files or their symbol lists. Board scripts live outside this repo.
- Claude may write commit messages (end with `Assisted-by: Claude <model>`). Push only after the user confirms.
- Do not modify the `llama.cpp/`, `NeMo-Speech.cpp/` or `SenseVoice/` submodule; NeMo changes are `asr/patches/`, and SenseVoice changes are `sensevoice/patches/` and `sensevoice/include/`. Upstream backend snapshots go to the `vendor` branch unmodified; changes go to `main`.
- Host library and skel must always come from the same build (build ID check).
- Keep other HTP generations building; do not remove `__HVX_ARCH__` branches.
- Keep future `vendor` merges low-conflict:
  - Isolate fork-specific logic in dedicated files/headers (e.g. `htp-fusa-*` / `htp-v73-*` helpers) and leave only minimal single-point hook calls in upstream-owned files (`ggml-hexagon.cpp`, `htp-kparams.cpp`, `htp/main.c`, `htp/flash-attn-ops.c`, etc.).
  - Do not reformat, rename, or restructure upstream control flow.
  - Prefer additive policy helpers and guard FuSa-only hooks cleanly (`#ifdef HTP_YIELD_*` or thin inline wrappers) with concise `// fork:` / `// fusa:` comments.
  - Converge back to upstream when an upstream release matches or beats a fork override (retire redundant fork diffs rather than layering new overrides on top).
