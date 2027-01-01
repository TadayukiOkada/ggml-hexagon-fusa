"""Exercise the generated launchers without a cross toolchain or a device."""

from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class AsrPackage(unittest.TestCase):
    @unittest.skipUnless(all((ROOT / name / "LICENSE").is_file()
                             for name in ("llama.cpp", "NeMo-Speech.cpp")),
                         "package.sh needs the llama.cpp and NeMo submodules")
    def test_nemo_launchers(self):
        with tempfile.TemporaryDirectory() as temp:
            build = Path(temp) / "build"
            nemo = build / "asr/nemo-build/bin"
            skels = build / "ggml/src/ggml-hexagon"
            for directory in (nemo, skels, build / "bin"):
                directory.mkdir(parents=True)
            (build / "CMakeCache.txt").touch()
            (build / "hexagon-build-id.txt").write_text("stub\n")
            (build / "bin/libggml-hexagon.so").touch()
            (skels / "libggml-htp-v73.so").touch()
            for tool in ("nemo-speech", "test_backend_storage"):
                path = nemo / tool
                path.write_text('#!/bin/sh\nprintf "%s\\n" "$0" "${LD_LIBRARY_PATH%%:*}" "$1"\n')
                path.chmod(0o755)

            for option, exe, lib in (("--asr", ".", "."), ("", "nemo-speech", "nemo-speech"),
                                     ("--split", "bin", "lib/nemo-speech")):
                pkg = Path(temp) / (option or "flat")
                subprocess.run(["bash", ROOT / "scripts/package.sh", *option.split(), build, pkg],
                               check=True, capture_output=True)
                for tool in ("nemo-speech", "test_backend_storage"):
                    with self.subTest(layout=option, tool=tool):
                        args = [pkg / "run.sh", tool, "one argument"]
                        actual = subprocess.check_output(args, text=True).splitlines()
                        self.assertEqual(actual, [str(pkg / exe / tool), str(pkg / lib), "one argument"])
