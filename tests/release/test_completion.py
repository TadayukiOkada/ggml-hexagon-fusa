"""Exercise the v73 completion adapter at the common_init_from_params boundary."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

# A small caller lets us check the effective options without a model or SDK.
CALLER = """\
struct Params {
    bool embedding;
    int n_parallel, n_outputs_max, n_outputs_max_per_seq, n_ubatch;
};
static bool guidance = false;
static Params common_init_from_params(Params p) {
    // Model metadata is available only after the adapter sets the output limit.
    if (guidance) p.n_parallel *= 2;
    if (p.n_outputs_max && p.n_outputs_max < p.n_parallel) p.n_outputs_max = -1;
    return p;
}
static Params init(Params params) {
    auto llama_init = common_init_from_params(params);
    return llama_init;
}
int main() {
    auto normal = init({false, 1, 0, 1, 512});
    if (normal.n_outputs_max != EXPECTED || normal.n_ubatch != 512) return 1;
    if (init({true, 1, 0, 1, 512}).n_outputs_max != 0) return 2;
    if (init({false, 2, 0, 1, 512}).n_outputs_max != 0) return 3;
    if (init({false, 1, 8, 1, 512}).n_outputs_max != 8) return 4;
    if (init({false, 1, 0, 4, 512}).n_outputs_max != 0) return 5;
    guidance = true;
    auto cfg = init({false, 1, 0, 1, 512});
    if (cfg.n_parallel != 2 || cfg.n_outputs_max != EXPECTED || cfg.n_ubatch != 512) return 6;
}
"""


@unittest.skipUnless(shutil.which("cmake"), "no CMake")
class Completion(unittest.TestCase):
    def test_v73_output_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "tools/completion/completion.cpp"
            src.parent.mkdir(parents=True)
            src.write_text(CALLER)
            (root / "CMakeLists.txt").write_text("""\
cmake_minimum_required(VERSION 3.21)
project(completion_test CXX)
set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
add_executable(llama-completion-impl tools/completion/completion.cpp)
target_compile_definitions(llama-completion-impl PRIVATE EXPECTED=${EXPECTED})
include("${ADAPTER}")
hexagon_adapt_completion()
""")
            for arch, expected in [("v73", 2), ("v79", 0), ("v73;v79", 0)]:
                with self.subTest(arch=arch):
                    build = root / arch.replace(";", "-")
                    subprocess.run(["cmake", "-S", root, "-B", build,
                                    f"-DADAPTER={ROOT}/cmake/v73-completion.cmake",
                                    f"-DGGML_HEXAGON_HTP_ARCHS={arch}", f"-DEXPECTED={expected}"],
                                   check=True, timeout=60)
                    subprocess.run(["cmake", "--build", build], check=True, timeout=60)
                    subprocess.run([build / "llama-completion-impl"], check=True, timeout=10)
                    self.assertEqual(src.read_text(), CALLER)
