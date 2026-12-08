import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_calib


def whitespace_tokens(text: str) -> int:
    return len(text.split())


class MakeCalibTests(unittest.TestCase):
    def test_pack_and_mix_is_deterministic_and_respects_min_tokens(self):
        convs = [f"user turn {i} " + ("word " * 24) + "\n" for i in range(12)]
        wiki = [f"wiki {i} " + ("token " * 19) for i in range(10)]
        wiki.append("too short")

        a = make_calib.build_calibration_samples(
            conv_texts=convs,
            wiki_texts=wiki,
            token_len_fn=whitespace_tokens,
            n_conv=4,
            n_wiki=4,
            min_conv_tokens=60,
            min_wiki_tokens=20,
            seed=7,
        )
        b = make_calib.build_calibration_samples(
            conv_texts=convs,
            wiki_texts=wiki,
            token_len_fn=whitespace_tokens,
            n_conv=4,
            n_wiki=4,
            min_conv_tokens=60,
            min_wiki_tokens=20,
            seed=7,
        )
        self.assertEqual(a, b)
        self.assertEqual(len(a), 8)
        for sample in a:
            self.assertGreaterEqual(whitespace_tokens(sample), 20)
            self.assertNotIn("too short", sample)

    def test_load_conversations_jsonl_and_bfcl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            conv_jsonl = root / "convs.jsonl"
            conv_jsonl.write_text(
                json.dumps({"text": "preformatted sample\n"})
                + "\n"
                + json.dumps({"messages": [{"role": "user", "content": "hi"}], "tools": [{"name": "t"}]})
                + "\n",
                encoding="utf-8",
            )
            bfcl_dir = root / "bfcl"
            bfcl_dir.mkdir()
            (bfcl_dir / "sample_result.json").write_text(
                json.dumps(
                    {
                        "inference_log": [{"content": {"formatted_prompt": "<|user|>call<|assistant|>"}}],
                        "result": "fn()<|typed_calls|>extra",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            rendered = make_calib.load_conversations(
                conv_jsonl=conv_jsonl,
                bfcl_dir=bfcl_dir,
                render_messages_fn=lambda msgs, tools: f"T:{len(tools or [])}:{msgs[0]['content']}\n",
                eos_token="<|end|>",
            )
            self.assertEqual(
                rendered,
                [
                    "preformatted sample\n",
                    "T:1:hi\n",
                    "<|user|>call<|assistant|>fn()<|end|>\n",
                ],
            )

    def test_write_outputs_jsonl_and_txt_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_jsonl = root / "calib.jsonl"
            out_txt = root / "calib.txt"
            samples = ["sample one", "sample two"]
            count = make_calib.write_outputs(samples, out_jsonl, out_txt)
            self.assertEqual(count, 2)
            rows = [json.loads(line)["text"] for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows, samples)
            self.assertEqual(out_txt.read_text(encoding="utf-8"), "sample one\nsample two\n")

    def test_quantize_sh_dry_run(self):
        script = Path(__file__).resolve().parent / "quantize.sh"
        res = subprocess.run(
            [
                "bash",
                str(script),
                "--model",
                "Qwen/Qwen3.5-0.8B",
                "--dataset",
                "calib.jsonl",
                "--out",
                "out_dir",
                "--format",
                "q4_0",
                "--disable-mtp-export",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("AR_DISABLE_GGUF_MTP_EXPORT=1", res.stdout)
        self.assertIn("--format gguf:q4_0", res.stdout)
        self.assertIn("--iters 200", res.stdout)
        self.assertIn("--nsamples 256", res.stdout)
        self.assertIn("--seqlen 512", res.stdout)
        self.assertIn("--enable_alg_ext", res.stdout)


if __name__ == "__main__":
    unittest.main()
