#!/usr/bin/env python3
#!/usr/bin/env python3
"""Generate calibration conversations with the target model's own BF16 weights (greedy, CUDA).

Each prompt of self_calib_prompts.build_prompt_pool(450)[:400] is rendered with the model's chat template
(with tool schemas where the prompt has them), answered greedily (max 192 new tokens), and written as
{"text": prompt + answer + eos} to a JSONL file for make_calib.py --conversations.

Usage: gen_self_calib.py --model <hf model id or local snapshot> --out <self_calib.jsonl>
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from self_calib_prompts import build_prompt_pool  # noqa: E402


def generate_self_calib(hf_dir: str, out_jsonl: Path, prompts: list):
    tok = AutoTokenizer.from_pretrained(hf_dir, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = 'left'

    model = AutoModelForCausalLM.from_pretrained(
        hf_dir, torch_dtype=torch.bfloat16, device_map='cuda:0', trust_remote_code=True
    )
    model.eval()
    eos = tok.eos_token or ''

    formatted_prompts = []
    for msg, tools in prompts:
        msgs = [{'role': 'user', 'content': msg}]
        try:
            if tools:
                txt = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)
            else:
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            if tools:
                tool_desc = json.dumps([t['function'] for t in tools])
                msgs_fb = [{'role': 'user', 'content': f'Available tools: {tool_desc}\n\nRequest: {msg}'}]
                txt = tok.apply_chat_template(msgs_fb, tokenize=False, add_generation_prompt=True)
            else:
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        formatted_prompts.append(txt)

    rows = []
    batch_size = 16
    with torch.no_grad():
        for start in range(0, len(formatted_prompts), batch_size):
            batch = formatted_prompts[start:start + batch_size]
            enc = tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=1024).to('cuda:0')
            in_len = enc['input_ids'].shape[1]
            out_ids = model.generate(
                **enc, max_new_tokens=192, do_sample=False, pad_token_id=tok.pad_token_id
            )
            for idx, ptxt in enumerate(batch):
                gen_txt = tok.decode(out_ids[idx, in_len:], skip_special_tokens=False)
                if eos and not gen_txt.endswith(eos):
                    gen_txt = gen_txt + eos
                rows.append({'text': ptxt + gen_txt + '\n'})

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Hugging Face model ID or local snapshot path")
    ap.add_argument("--out", required=True, type=Path, help="Output JSONL ({'text': ...} per line)")
    args = ap.parse_args()
    torch.manual_seed(0)
    generate_self_calib(args.model, args.out, build_prompt_pool(450)[:400])
