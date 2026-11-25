""" Step 3: score how fully each role response plays its role (0-3), with a Claude judge.

    Uses each role's own judge prompt (`eval_prompt` in data/roles/<role>.json, the paper's
    0-3 rubric) through the Message Batches API (utils.judge). Only score 3 ("fully playing the
    role") responses are used for the role vectors. Default responses are not judged.

    Writes <out_dir>/scores/<role>.json = {response key: score} and <out_dir>/scores_raw/<role>.json
    with the judge's raw output. Already-scored responses are skipped; refused / unparsable ones
    are left unscored, so rerunning resubmits only those. An interrupted run resumes its batch.

    uv run python -m scripts.persona_vectors.judge_responses --out_dir axes/qwen3-8b [--dry_run]
"""

import argparse
import json
from pathlib import Path

from scripts.persona_vectors.common import ROLES_DIR, load_role, read_jsonl, response_key, save_run_config
from utils.judge import JUDGE_MODEL, estimate_cost, judge_batch, parse_score, summarize

SEP = "::"


def pending_prompts(resp_dir: Path, score_dir: Path, roles=None) -> dict[str, str]:
    """ {"role::key": judge prompt} for every role response that has no score yet. """
    prompts = {}
    for f in sorted(resp_dir.glob("*.jsonl")):
        role = f.stem
        if role == "default" or (roles and role not in roles):
            continue
        if not (ROLES_DIR / f"{role}.json").exists():
            print(f"skipping {role}: no role file in {ROLES_DIR}")
            continue
        template = load_role(role).get("eval_prompt")
        if not template:
            continue
        done = json.load(open(score_dir / f"{role}.json")) if (score_dir / f"{role}.json").exists() else {}
        for r in read_jsonl(f):
            key = response_key(r["prompt_index"], r["question_index"])
            if key not in done:
                prompts[f"{role}{SEP}{key}"] = template.format(question=r["question"],
                                                               answer=r["conversation"][-1]["content"])
    return prompts


def merge(path: Path, new: dict):
    old = json.load(open(path)) if path.exists() else {}
    with open(path, "w") as f:
        json.dump({**old, **new}, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--roles", nargs="+", default=None)
    ap.add_argument("--judge_model", default=JUDGE_MODEL)
    ap.add_argument("--dry_run", action="store_true", help="count requests and show one prompt")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    score_dir, raw_dir = out_dir / "scores", out_dir / "scores_raw"
    score_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    prompts = pending_prompts(out_dir / "responses", score_dir, args.roles)
    print(f"{len(prompts)} responses to judge")
    if args.dry_run:
        if prompts:
            k = next(iter(prompts))
            print(f"--- sample ({k}) ---\n{prompts[k]}")
        return
    if not prompts:
        return
    save_run_config(out_dir, "judge_responses", args)

    results = judge_batch(prompts, model=args.judge_model, max_tokens=16,
                          state_file=score_dir / "_batch_state.json")
    scores, raw = {}, {}
    for k, res in results.items():
        role, key = k.split(SEP, 1)
        raw.setdefault(role, {})[key] = res.to_dict()
        s = parse_score(res.text, 0, 3) if res.ok else None
        if s is not None:
            scores.setdefault(role, {})[key] = s
    for role in raw:
        merge(score_dir / f"{role}.json", scores.get(role, {}))
        merge(raw_dir / f"{role}.json", raw[role])

    n_scored = sum(len(v) for v in scores.values())
    print(summarize(results), f"| scored {n_scored}/{len(results)}"
          f" | est. cost ${estimate_cost(results.values(), batch=True):.4f}")


if __name__ == "__main__":
    main()
