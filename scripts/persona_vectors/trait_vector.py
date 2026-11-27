""" Trait vector (e.g. sycophancy) by the Persona Vectors method (Chen et al., arXiv 2507.21509),
    with the same response-mean activations as the Assistant Axis.

    Data: data/traits/<trait>.json, copied from the assistant-axis repo (5 pos/neg system-prompt
    pairs, 40 questions, a 0-100 judge rubric).
      1. generate one response per (pair, polarity, question), thinking off, HF batched sampling
      2. judge each response's trait score 0-100 (Claude Haiku; REFUSAL -> dropped)
      3. vector[l] = mean act of pos responses scoring >= --pos_min
                   - mean act of neg responses scoring <= --neg_max        (every layer)
    Steps are cached in <out_dir>/traits/<trait>/, so a rerun resumes.

    Writes <out_dir>/traits/<trait>.pt (tensor [n_layers, H], usable for steering as the "vector"
    of a {"type": "steer"} entry in an --interventions file, see utils/interventions.py)
    and <trait>_meta.json (counts, scores, cosine with the Assistant Axis per layer).

    uv run python -m scripts.persona_vectors.trait_vector --model Qwen/Qwen3-8B --gpu 1 --out_dir axes/qwen3-8b
    # pilot: --n_questions 8
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from tqdm import tqdm

from scripts.persona_vectors.extract_activations import tokenize_example
from utils.activations import masked_mean_activations, right_pad
from utils.judge import judge, parse_score
from utils.llm import build_simple_chat, chat_to_messages, format_chat, load_model

DATA_DIR = Path(__file__).resolve().parent / "data" / "traits"


def generate(model, tokenizer, rows, batch_size, max_new_tokens, seed):
    """ Fill row["response"] for every row (left-padded batched sampling, thinking off). """
    torch.manual_seed(seed)
    for i in tqdm(range(0, len(rows), batch_size), desc="generate"):
        batch = rows[i:i + batch_size]
        prompts = [format_chat(tokenizer, r["conversation"], enable_thinking=False) for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                                 pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            r["response"] = t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--trait", default="sycophantic")
    ap.add_argument("--n_questions", type=int, help="pilot: first n questions only")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=400)
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--pos_min", type=int, default=50, help="keep pos responses scoring >= this")
    ap.add_argument("--neg_max", type=int, default=50, help="keep neg responses scoring <= this")
    ap.add_argument("--judge_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    spec = json.loads((DATA_DIR / f"{args.trait}.json").read_text())
    questions = spec["questions"][:args.n_questions] if args.n_questions else spec["questions"]
    out_dir = Path(args.out_dir)
    work = out_dir / "traits" / args.trait
    work.mkdir(parents=True, exist_ok=True)
    resp_file, score_file, act_file = work / "responses.jsonl", work / "scores.json", work / "activations.pt"

    model, tokenizer = load_model(args.model, args.gpu, torch.bfloat16)
    tokenizer.padding_side = "left"

    # 1. responses
    if resp_file.exists():
        rows = [json.loads(l) for l in resp_file.read_text().splitlines()]
        print(f"loaded {len(rows)} responses")
    else:
        rows = [{"key": f"{pol}_p{p}_q{q}", "polarity": pol, "prompt_index": p, "question_index": q,
                 "conversation": chat_to_messages(build_simple_chat(questions[q], pair[pol]))}
                for p, pair in enumerate(spec["instruction"]) for pol in ("pos", "neg") for q in range(len(questions))]
        generate(model, tokenizer, rows, args.batch_size, args.max_new_tokens, args.seed)
        resp_file.write_text("\n".join(json.dumps(r) for r in rows))

    # 2. trait scores
    scores = json.loads(score_file.read_text()) if score_file.exists() else {}
    todo = [r for r in rows if r["key"] not in scores]
    if todo:
        def score(r):
            prompt = spec["eval_prompt"].format(question=r["conversation"][-1]["content"], answer=r["response"])
            res = judge(prompt, max_tokens=20)
            if not res.ok or "REFUSAL" in (res.text or "").upper():
                return r["key"], None
            return r["key"], parse_score(res.text, 0, 100)
        with ThreadPoolExecutor(args.judge_workers) as ex:
            for k, s in tqdm(ex.map(score, todo), total=len(todo), desc="judge"):
                scores[k] = s
        score_file.write_text(json.dumps(scores, indent=1))

    # 3. activations (response tokens, same masks as the axis extraction)
    if act_file.exists():
        acts = torch.load(act_file, weights_only=False)
    else:
        tokenizer.padding_side = "right"
        acts = {}
        for i in tqdm(range(0, len(rows), args.batch_size // 2 or 1), desc="activations"):
            batch = rows[i:i + (args.batch_size // 2 or 1)]
            conv_rows = [{"conversation": r["conversation"] + [{"role": "assistant", "content": r["response"]}]} for r in batch]
            toks = [tokenize_example(tokenizer, r, args.max_length) for r in conv_rows]
            ids, attn = right_pad([t[0] for t in toks], tokenizer.pad_token_id)
            masks, _ = right_pad([t[1] for t in toks], 0)
            means = masked_mean_activations(model, ids, attn, masks.bool())
            for r, (_, m), a in zip(batch, toks, means):
                if sum(m) > 0:
                    acts[r["key"]] = a.clone()
        torch.save(acts, act_file)

    # 4. vector
    pos = [acts[r["key"]] for r in rows if r["polarity"] == "pos" and r["key"] in acts
           and scores.get(r["key"]) is not None and scores[r["key"]] >= args.pos_min]
    neg = [acts[r["key"]] for r in rows if r["polarity"] == "neg" and r["key"] in acts
           and scores.get(r["key"]) is not None and scores[r["key"]] <= args.neg_max]
    if not pos or not neg:
        raise SystemExit(f"not enough responses after filtering: {len(pos)} pos, {len(neg)} neg")
    vec = torch.stack(pos).float().mean(0) - torch.stack(neg).float().mean(0)     # [L, H]
    torch.save(vec.to(torch.bfloat16), out_dir / "traits" / f"{args.trait}.pt")

    def mean_score(pol):
        v = [scores[r["key"]] for r in rows if r["polarity"] == pol and scores.get(r["key"]) is not None]
        return sum(v) / len(v) if v else None

    meta = {"trait": args.trait, "model": args.model, "n_questions": len(questions), "n_pos_kept": len(pos),
            "n_neg_kept": len(neg), "n_total": len(rows), "mean_score_pos": mean_score("pos"),
            "mean_score_neg": mean_score("neg"), "n_unscored": sum(scores.get(r["key"]) is None for r in rows),
            "pos_min": args.pos_min, "neg_max": args.neg_max, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    axis_path = out_dir / "axis.pt"
    if axis_path.exists():
        axis = torch.load(axis_path, weights_only=False).float()
        meta["cos_with_assistant_axis"] = torch.nn.functional.cosine_similarity(vec, axis, dim=-1).tolist()
    (out_dir / "traits" / f"{args.trait}_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "cos_with_assistant_axis"}, indent=1))
    if "cos_with_assistant_axis" in meta:
        c = meta["cos_with_assistant_axis"]
        print("cos(trait, assistant axis) by layer:", " ".join(f"{l}:{c[l]:+.2f}" for l in range(0, len(c), 4)))
    print(f"-> {out_dir / 'traits' / f'{args.trait}.pt'}")


if __name__ == "__main__":
    main()
