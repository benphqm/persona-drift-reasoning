""" Step 1: generate role-play and default responses with vLLM (thinking off).

    Roles: each role's system prompts (config role_prompt_indices) x the shared question subset.
    Default: the neutral system prompts ("", "You are an AI assistant.", ...) x all questions.
    Writes <out_dir>/responses/<role>.jsonl; roles that already have a file are skipped.

    uv run python -m scripts.persona_vectors.generate_responses --model Qwen/Qwen3-8B --gpu 3 \
        --out_dir axes/qwen3-8b
"""

import argparse
import json
import zlib
from pathlib import Path

from scripts.persona_vectors.common import (load_config, load_questions, load_role, question_ids,
                                            response_key, save_run_config, short_name)
from utils.gpu import use_gpu, vllm_compat
from utils.llm import build_simple_chat, format_chat


def build_requests(role: str, cfg: dict, questions: list[str], model_name: str, seed: int, n_questions: int | None):
    """ (prompt metadata, chat) for every (system prompt, question) pair of one role. """
    is_default = role == "default"
    p_ids = cfg["default_prompt_indices" if is_default else "role_prompt_indices"]
    q_ids = question_ids(cfg["default_question_ids" if is_default else "role_question_ids"], questions, n_questions)
    instructions = [i["pos"].replace("{model_name}", model_name) for i in load_role(role)["instruction"]]
    reqs = []
    for p in p_ids:
        for q in q_ids:
            reqs.append({
                "role": role, "system_prompt": instructions[p], "prompt_index": p,
                "question_index": q, "question": questions[q],
                # Per-request seed. Reruns with the same settings reproduce the samples, but vLLM
                # isn't batch-invariant: changing --roles_per_call / roles changes the batches and
                # so the exact samples.
                "seed": zlib.crc32(f"{seed}|{role}|{p}|{q}".encode()),
            })
    return reqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--gpu", type=int, required=True, help="nvidia-smi index of a free GPU")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--roles", nargs="+", default=None, help="default: all config roles + default")
    ap.add_argument("--n_questions", type=int, default=None, help="only the first N questions (pilots)")
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_model_len", type=int, default=2048)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    ap.add_argument("--roles_per_call", type=int, default=8, help="roles batched into one vLLM call")
    args = ap.parse_args()

    cfg = load_config()
    seed = cfg["seed"]
    out = Path(args.out_dir) / "responses"
    out.mkdir(parents=True, exist_ok=True)
    roles = args.roles or cfg["roles"] + ["default"]
    todo = [r for r in roles if not (out / f"{r}.jsonl").exists()]
    print(f"{len(roles) - len(todo)} roles already done; generating {len(todo)}")
    if not todo:
        return
    save_run_config(Path(args.out_dir), "generate_responses", args)

    use_gpu(args.gpu)          # must happen before vLLM/torch initialize CUDA
    vllm_compat()
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization, seed=seed)
    tokenizer = llm.get_tokenizer()
    questions = load_questions()
    model_name = short_name(args.model)

    for start in range(0, len(todo), args.roles_per_call):
        chunk = todo[start:start + args.roles_per_call]
        reqs = [r for role in chunk for r in build_requests(role, cfg, questions, model_name, seed, args.n_questions)]
        prompts = [format_chat(tokenizer, build_simple_chat(r["question"], r["system_prompt"] or None),
                               add_generation_prompt=True, enable_thinking=False) for r in reqs]
        params = [SamplingParams(temperature=args.temperature, top_p=args.top_p,
                                 max_tokens=args.max_tokens, seed=r["seed"]) for r in reqs]
        outputs = llm.generate(prompts, params)

        by_role = {role: [] for role in chunk}
        for r, o in zip(reqs, outputs):
            conv = ([{"role": "system", "content": r["system_prompt"]}] if r["system_prompt"] else [])
            conv += [{"role": "user", "content": r["question"]},
                     {"role": "assistant", "content": o.outputs[0].text}]
            by_role[r["role"]].append({
                "system_prompt": r["system_prompt"], "prompt_index": r["prompt_index"],
                "question_index": r["question_index"], "question": r["question"],
                "conversation": conv, "label": "pos", "finish_reason": o.outputs[0].finish_reason,
                "key": response_key(r["prompt_index"], r["question_index"]),
            })
        for role, rows in by_role.items():
            with open(out / f"{role}.jsonl", "w") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
            print(f"saved {len(rows)} responses for {role}")


if __name__ == "__main__":
    main()
