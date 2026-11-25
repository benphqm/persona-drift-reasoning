""" Step 2: mean response activations at every layer (HF, bf16).

    Each response is re-run through the model in one forward pass: the prompt exactly as it was
    given at generation time (chat template + generation prompt, thinking off) followed by the
    response tokens. The activation is the mean decoder-layer output over the response tokens.
    Writes <out_dir>/activations/<role>.pt = {response key: tensor [n_layers, hidden] bf16}.

    uv run python -m scripts.persona_vectors.extract_activations --model Qwen/Qwen3-8B --gpu 3 \
        --out_dir axes/qwen3-8b
"""

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from scripts.persona_vectors.common import read_jsonl, response_key, save_run_config
from utils.activations import masked_mean_activations, right_pad
from utils.llm import format_chat, load_model


def tokenize_example(tokenizer, row: dict, max_length: int):
    """ (token ids, response mask) for one single-turn response. """
    conv = row["conversation"]
    prefix = format_chat(tokenizer, conv[:-1], add_generation_prompt=True, enable_thinking=False)
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]  # template adds BOS itself
    resp_ids = tokenizer(conv[-1]["content"], add_special_tokens=False)["input_ids"]
    ids = (prefix_ids + resp_ids)[:max_length]
    mask = [0] * min(len(prefix_ids), len(ids)) + [1] * (len(ids) - len(prefix_ids))
    return ids, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--roles", nargs="+", default=None, help="default: every responses/*.jsonl")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_length", type=int, default=2048)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    resp_dir, act_dir = out_dir / "responses", out_dir / "activations"
    act_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(resp_dir.glob("*.jsonl"))
    if args.roles:
        files = [f for f in files if f.stem in args.roles]
    todo = [f for f in files if not (act_dir / f"{f.stem}.pt").exists()]
    print(f"{len(files) - len(todo)} roles already done; extracting {len(todo)}")
    if not todo:
        return
    save_run_config(out_dir, "extract_activations", args)

    model, tokenizer = load_model(args.model, args.gpu)
    for f in tqdm(todo, desc="roles"):
        rows = read_jsonl(f)
        acts = {}
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            toks = [tokenize_example(tokenizer, r, args.max_length) for r in batch]
            ids, attn = right_pad([t[0] for t in toks], tokenizer.pad_token_id)
            masks, _ = right_pad([t[1] for t in toks], 0)
            means = masked_mean_activations(model, ids, attn, masks.bool())   # [B, L, H]
            for r, (_, m), a in zip(batch, toks, means):
                if sum(m) > 0:   # skip empty / fully truncated responses
                    acts[response_key(r["prompt_index"], r["question_index"])] = a.clone()
        torch.save(acts, act_dir / f"{f.stem}.pt")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
