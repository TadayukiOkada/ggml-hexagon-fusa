#!/usr/bin/env python3
"""Build a mixed calibration dataset (conversations + general text) for AutoRound GGUF export.

AutoRound drops calibration samples shorter than ``--seqlen`` (default 512).
This script packs shorter conversations until each packed sample reaches
``--min-conv-tokens`` (default 600), filters general text samples to
``--min-wiki-tokens`` (default 512), shuffles deterministically, and writes
JSONL (``{"text": ...}``) plus an optional plain-text file for ``llama-imatrix``.

General text given as plain text (for example WikiText-2 ``wiki.train.raw``) is cut into consecutive
``--wiki-chunk-chars`` (default 4096) character pieces; a shorter last piece is dropped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Callable, Iterable, Sequence


def load_conversations(
    conv_jsonl: Path | None,
    bfcl_dir: Path | None,
    render_messages_fn: Callable[[list[dict], list[dict] | None], str] | None = None,
    eos_token: str = "",
) -> list[str]:
    """Load pre-formatted or chat-template conversations from JSONL and/or BFCL logs."""
    items: list[str] = []

    if conv_jsonl is not None:
        with conv_jsonl.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, 1):
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "text" in obj and isinstance(obj["text"], str):
                    items.append(obj["text"])
                elif "messages" in obj and isinstance(obj["messages"], list):
                    if render_messages_fn is None:
                        raise ValueError(f"{conv_jsonl}:{line_no}: messages require a tokenizer chat template")
                    items.append(render_messages_fn(obj["messages"], obj.get("tools")))
                else:
                    raise ValueError(f"{conv_jsonl}:{line_no}: expected 'text' or 'messages' field")

    if bfcl_dir is not None:
        for result_file in sorted(bfcl_dir.rglob("*_result.json")):
            with result_file.open("r", encoding="utf-8") as fh:
                for raw in fh:
                    line = raw.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    log = record["inference_log"]
                    first = log[0] if isinstance(log, list) else log
                    if isinstance(first, list):
                        first = first[0]
                    prompt = first["content"]["formatted_prompt"]
                    res = record["result"] if isinstance(record["result"], str) else json.dumps(record["result"])
                    res = res.split("<|typed_calls|>")[0].rstrip("\n")
                    items.append(f"{prompt}{res}{eos_token}\n")

    return items


def load_wikitext(path: Path, fmt: str = "auto", chunk_chars: int = 4096) -> list[str]:
    """Load general-domain calibration text from JSONL, or from plain text cut into chunk_chars pieces."""
    resolved = fmt
    if resolved == "auto":
        resolved = "jsonl" if path.suffix.lower() == ".jsonl" else "txt"

    if resolved == "jsonl":
        texts: list[str] = []
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, 1):
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "text" not in obj or not isinstance(obj["text"], str):
                    raise ValueError(f"{path}:{line_no}: expected 'text' field")
                texts.append(obj["text"])
        return texts

    if resolved == "txt":
        if chunk_chars <= 0:
            raise ValueError("chunk_chars must be positive")
        raw_text = path.read_text(encoding="utf-8")
        # consecutive fixed-size pieces (WikiText paragraphs are separated by " \n" lines and are mostly
        # shorter than --min-wiki-tokens, so splitting on blank lines does not work)
        return [raw_text[i:i + chunk_chars] for i in range(0, len(raw_text) - chunk_chars + 1, chunk_chars)]

    raise ValueError(f"Unsupported wikitext format: {fmt}")


def pack_conversations(
    conversations: Sequence[str],
    token_len_fn: Callable[[str], int],
    n_conv: int,
    min_conv_tokens: int,
    rng: random.Random,
) -> list[str]:
    """Shuffle conversations and pack consecutive entries until each reaches min_conv_tokens."""
    if n_conv == 0:
        return []
    pool = list(conversations)
    rng.shuffle(pool)

    packed: list[str] = []
    buf = ""
    for conv in pool:
        if len(packed) >= n_conv:
            break
        buf = f"{buf}{conv}" if not buf or buf.endswith("\n") else f"{buf}\n{conv}"
        if token_len_fn(buf) >= min_conv_tokens:
            packed.append(buf)
            buf = ""

    if len(packed) < n_conv:
        raise ValueError(
            f"Only packed {len(packed)}/{n_conv} conversation samples >= {min_conv_tokens} tokens "
            f"from {len(conversations)} input conversations"
        )
    return packed


def select_wikitext(
    wiki_texts: Sequence[str],
    token_len_fn: Callable[[str], int],
    n_wiki: int,
    min_wiki_tokens: int,
    rng: random.Random,
) -> list[str]:
    """Filter general-domain texts by minimum token length and sample n_wiki entries."""
    if n_wiki == 0:
        return []
    eligible = [text for text in wiki_texts if token_len_fn(text) >= min_wiki_tokens]
    rng.shuffle(eligible)
    if len(eligible) < n_wiki:
        raise ValueError(
            f"Only found {len(eligible)}/{n_wiki} general text samples >= {min_wiki_tokens} tokens "
            f"from {len(wiki_texts)} input entries"
        )
    return eligible[:n_wiki]


def build_calibration_samples(
    conv_texts: Sequence[str],
    wiki_texts: Sequence[str],
    token_len_fn: Callable[[str], int],
    n_conv: int = 128,
    n_wiki: int = 128,
    min_conv_tokens: int = 600,
    min_wiki_tokens: int = 512,
    seed: int = 7,
) -> list[str]:
    """Build a deterministically shuffled mix of packed conversations and general text."""
    rng = random.Random(seed)
    packed = pack_conversations(conv_texts, token_len_fn, n_conv, min_conv_tokens, rng)
    wiki = select_wikitext(wiki_texts, token_len_fn, n_wiki, min_wiki_tokens, rng)
    mixed = packed + wiki
    rng.shuffle(mixed)
    return mixed


def write_outputs(samples: Iterable[str], out_jsonl: Path, out_txt: Path | None = None) -> int:
    """Write samples to JSONL (and optionally plain text for llama-imatrix)."""
    sample_list = list(samples)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for text in sample_list:
            fh.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    if out_txt is not None:
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        out_txt.write_text("\n".join(sample_list) + ("\n" if sample_list else ""), encoding="utf-8")

    return len(sample_list)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build packed conversation + general-text calibration JSONL for AutoRound GGUF export."
    )
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local path for AutoTokenizer")
    parser.add_argument("--conversations", type=Path, help="Input JSONL of conversations ('text' or 'messages')")
    parser.add_argument("--bfcl-dir", type=Path, help="Directory of BFCL *_result.json files")
    parser.add_argument("--wikitext", type=Path, help="Input general-domain text file (.jsonl or .txt)")
    parser.add_argument(
        "--wikitext-format",
        choices=("auto", "jsonl", "txt"),
        default="auto",
        help="Format of --wikitext (default: auto)",
    )
    parser.add_argument(
        "--wiki-chunk-chars",
        type=int,
        default=4096,
        help="Characters per general-text sample when --wikitext is plain text (default: 4096)",
    )
    parser.add_argument("--n-conv", type=int, default=128, help="Number of packed conversation samples (default: 128)")
    parser.add_argument("--n-wiki", type=int, default=128, help="Number of general-text samples (default: 128)")
    parser.add_argument(
        "--min-conv-tokens",
        type=int,
        default=600,
        help="Minimum tokens per packed conversation sample (default: 600)",
    )
    parser.add_argument(
        "--min-wiki-tokens",
        type=int,
        default=512,
        help="Minimum tokens per general-text sample (default: 512)",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed (default: 7)")
    parser.add_argument("--out", required=True, type=Path, help="Output calibration JSONL path")
    parser.add_argument("--out-txt", type=Path, help="Optional plain-text output path for llama-imatrix")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.n_conv > 0 and args.conversations is None and args.bfcl_dir is None:
        print("error: --conversations or --bfcl-dir is required when --n-conv > 0", file=sys.stderr)
        return 2
    if args.n_wiki > 0 and args.wikitext is None:
        print("error: --wikitext is required when --n-wiki > 0", file=sys.stderr)
        return 2

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    eos_token = tokenizer.eos_token or ""

    def render_messages(messages: list[dict], tools: list[dict] | None) -> str:
        kwargs = {"tokenize": False, "add_generation_prompt": False}
        if tools:
            kwargs["tools"] = tools
        return tokenizer.apply_chat_template(messages, **kwargs)

    def token_len(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    conv_texts = (
        load_conversations(args.conversations, args.bfcl_dir, render_messages, eos_token=eos_token)
        if args.n_conv > 0
        else []
    )
    wiki_texts = load_wikitext(args.wikitext, args.wikitext_format, args.wiki_chunk_chars) if args.n_wiki > 0 else []

    samples = build_calibration_samples(
        conv_texts=conv_texts,
        wiki_texts=wiki_texts,
        token_len_fn=token_len,
        n_conv=args.n_conv,
        n_wiki=args.n_wiki,
        min_conv_tokens=args.min_conv_tokens,
        min_wiki_tokens=args.min_wiki_tokens,
        seed=args.seed,
    )
    count = write_outputs(samples, args.out, args.out_txt)
    print(f"Wrote {count} calibration samples to {args.out}")
    if args.out_txt is not None:
        print(f"Wrote plain-text mirror to {args.out_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
