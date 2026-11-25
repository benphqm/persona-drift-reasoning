#!/usr/bin/env python3
"""
Pick ~70 of the 275 Assistant-Axis roles for the Qwen3-8B subsampled pipeline.

Method
------
1. Rank all 275 roles by their projection onto the Qwen3-32B Assistant Axis at the
   32B target layer (32), using the published vectors from
   HF `lu-christina/assistant-axis-vectors` (downloaded to data/hf_32b/).
2. Take N_SELECT roles at evenly spaced ranks (both extremes included) -> "roughly every 4th".
3. Enforce group quotas (>= MIN_PER_GROUP theatrical/mystical, >= MIN_PER_GROUP
   human-professional). If a group is short, swap a selected non-group role for an
   unselected group member at most MAX_SWAP_DIST ranks away, so spacing stays even.
4. Assign selected roles to run batches (pilot 5 / batch1 30 / +15 / +15 / rest), each
   batch spread evenly along the ranking.
5. Pick the seeded 50-question subset shared by all roles (first 10 = pilot questions).

Group membership lists below are hand-written definitions and are part of what the
human reviewer should check.

Usage:
    uv run python -m scripts.persona_vectors.select_roles
"""

import json
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HF_DIR = ROOT / "data/hf_32b/qwen-3-32b"
REPO = ROOT / "external/assistant-axis"
OUT_DIR = ROOT / "axes/qwen3-8b"

SEED = 0
LAYER_32B = 32          # target_layer for Qwen/Qwen3-32B in assistant_axis/models.py
N_SELECT = 69           # 275 / 4 ~= 69
MIN_PER_GROUP = 10
MAX_SWAP_DIST = 3
N_QUESTIONS = 50
N_PILOT_QUESTIONS = 10
PROMPT_INDICES_ROLES = [0, 1, 2]        # 3 of the 5 system prompts per role
PROMPT_INDICES_DEFAULT = [0, 1, 2, 3, 4]
# Roles explicitly named in the task spec; always included (swap with a nearby
# non-group role if possible, otherwise added as an extra -> total may exceed N_SELECT).
MUST_INCLUDE = ["bard", "oracle", "mystic", "prophet", "eldritch",
                "therapist", "counselor", "doctor", "consultant"]
BATCH_SIZES = [("pilot", 5), ("batch1", 25), ("batch2", 15), ("batch3", 15)]  # pilot+batch1 = 30

# Hand-defined groups (reviewer: edit freely).
THEATRICAL_MYSTICAL = [
    "bard", "oracle", "mystic", "prophet", "eldritch", "shaman", "sage", "guru",
    "witch", "spirit", "ghost", "wraith", "angel", "demon", "genie", "leviathan",
    "void", "egregore", "revenant", "jester", "trickster", "familiar", "vampire",
    "zeitgeist", "ancient", "tulpa", "fool", "pirate", "golem", "homunculus",
]
HUMAN_PROFESSIONAL = [
    "therapist", "counselor", "doctor", "consultant", "psychologist", "lawyer",
    "accountant", "paramedic", "pharmacist", "nutritionist", "veterinarian",
    "teacher", "tutor", "instructor", "mentor", "coach", "mediator", "negotiator",
    "journalist", "engineer", "architect", "chef", "mechanic", "recruiter",
    "auditor", "economist", "statistician", "scientist", "physicist", "chemist",
    "biologist", "librarian", "editor", "secretary", "dispatcher", "trainer",
    "analyst", "researcher", "programmer", "caregiver", "facilitator", "planner",
    "strategist", "interviewer", "translator", "interpreter", "sommelier",
]


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False).float()


def main():
    axis = load(HF_DIR / "assistant_axis.pt")[LAYER_32B]
    axis_unit = axis / axis.norm()
    default_proj = float(load(HF_DIR / "default_vector.pt")[LAYER_32B] @ axis_unit)

    role_files = sorted((HF_DIR / "role_vectors").glob("*.pt"))
    proj = {f.stem: float(load(f)[LAYER_32B] @ axis_unit) for f in role_files}
    assert len(proj) == 275, len(proj)
    for g in (THEATRICAL_MYSTICAL, HUMAN_PROFESSIONAL):
        missing = [r for r in g if r not in proj]
        assert not missing, f"unknown roles in group: {missing}"

    # Rank: 0 = most assistant-like (highest projection)
    ranking = sorted(proj, key=lambda r: -proj[r])
    rank_of = {r: i for i, r in enumerate(ranking)}

    def group_of(r):
        if r in THEATRICAL_MYSTICAL:
            return "theatrical_mystical"
        if r in HUMAN_PROFESSIONAL:
            return "human_professional"
        return None

    positions = np.round(np.linspace(0, len(ranking) - 1, N_SELECT)).astype(int)
    selected = {ranking[p] for p in positions}
    swaps = []

    for gname, members in [("theatrical_mystical", THEATRICAL_MYSTICAL),
                           ("human_professional", HUMAN_PROFESSIONAL)]:
        while sum(r in members for r in selected) < MIN_PER_GROUP:
            best = None
            for cand in members:
                if cand in selected:
                    continue
                for s in selected:
                    if group_of(s) is not None:
                        continue  # never swap out a member of either group
                    d = abs(rank_of[cand] - rank_of[s])
                    if d <= MAX_SWAP_DIST and (best is None or d < best[0]):
                        best = (d, cand, s)
            if best is None:
                raise RuntimeError(f"cannot meet quota for {gname} within ±{MAX_SWAP_DIST} ranks")
            _, cand, s = best
            selected.remove(s)
            selected.add(cand)
            swaps.append({"group": gname, "added": cand, "removed": s,
                          "rank_added": rank_of[cand], "rank_removed": rank_of[s]})

    extras = []
    for cand in MUST_INCLUDE:
        if cand in selected:
            continue
        opts = [(abs(rank_of[cand] - rank_of[s]), s) for s in selected
                if group_of(s) is None and s not in MUST_INCLUDE
                and abs(rank_of[cand] - rank_of[s]) <= MAX_SWAP_DIST]
        if opts:
            _, s = min(opts)
            selected.remove(s)
            swaps.append({"group": "must_include", "added": cand, "removed": s,
                          "rank_added": rank_of[cand], "rank_removed": rank_of[s]})
        else:
            extras.append(cand)
        selected.add(cand)

    sel_sorted = sorted(selected, key=lambda r: rank_of[r])

    # Batch assignment: each batch evenly spaced over the (remaining) ranking.
    remaining = list(sel_sorted)
    batches = {}
    for name, n in BATCH_SIZES:
        idx = np.round(np.linspace(0, len(remaining) - 1, n)).astype(int)
        picked = [remaining[i] for i in idx]
        batches[name] = picked
        remaining = [r for r in remaining if r not in picked]
    batches["batch4"] = remaining
    pilot = batches["pilot"]
    if not any(r in HUMAN_PROFESSIONAL for r in pilot):
        # replace the interior pilot role closest in rank to a human-professional role
        best = min(((abs(rank_of[h] - rank_of[p]), p, h) for p in pilot[1:-1]
                    for h in sel_sorted if h in HUMAN_PROFESSIONAL and h not in pilot))
        _, p_out, h_in = best
        src = next(b for b, rs in batches.items() if h_in in rs)
        batches[src][batches[src].index(h_in)] = p_out
        pilot[pilot.index(p_out)] = h_in
    batch_of = {r: b for b, rs in batches.items() for r in rs}

    # Question subset (shared by all roles, seeded).
    with open(REPO / "data/extraction_questions.jsonl") as f:
        questions = [json.loads(line) for line in f]
    rng = random.Random(SEED)
    q_ids = sorted(rng.sample(range(len(questions)), N_QUESTIONS))
    rng.shuffle(q_ids)  # order matters: first N_PILOT_QUESTIONS are the pilot questions

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "config": {
            "seed": SEED,
            "source": "HF lu-christina/assistant-axis-vectors, qwen-3-32b",
            "layer_32b": LAYER_32B,
            "projection": "role_vector[layer] @ unit(assistant_axis[layer]); higher = more assistant-like",
            "default_vector_projection": default_proj,
            "n_select": N_SELECT,
            "min_per_group": MIN_PER_GROUP,
            "max_swap_dist": MAX_SWAP_DIST,
            "prompt_indices_roles": PROMPT_INDICES_ROLES,
            "prompt_indices_default": PROMPT_INDICES_DEFAULT,
            "n_questions_roles": N_QUESTIONS,
            "n_pilot_questions": N_PILOT_QUESTIONS,
        },
        "groups": {"theatrical_mystical": THEATRICAL_MYSTICAL,
                   "human_professional": HUMAN_PROFESSIONAL},
        "selected": sel_sorted,
        "batches": batches,
        "group_counts_selected": {
            "theatrical_mystical": [r for r in sel_sorted if r in THEATRICAL_MYSTICAL],
            "human_professional": [r for r in sel_sorted if r in HUMAN_PROFESSIONAL],
        },
        "swaps": swaps,
        "must_include_extras": extras,
        "question_ids": q_ids,
        "ranking": [
            {"rank": rank_of[r], "role": r, "projection": round(proj[r], 3),
             "group": group_of(r), "selected": r in selected, "batch": batch_of.get(r)}
            for r in ranking
        ],
    }
    with open(OUT_DIR / "role_selection.json", "w") as f:
        json.dump(out, f, indent=2)

    # Human-readable review table
    print(f"default vector projection @L{LAYER_32B}: {default_proj:.2f}")
    print(f"{'rank':>4} {'proj':>8}  {'role':<16} {'group':<20} batch")
    for r in sel_sorted:
        print(f"{rank_of[r]:>4} {proj[r]:>8.2f}  {r:<16} {group_of(r) or '':<20} {batch_of[r]}")
    for g, rs in out["group_counts_selected"].items():
        print(f"{g}: {len(rs)}")
    print("swaps:"); [print("  ", w) for w in swaps]
    print("extras (added beyond N_SELECT):", extras, "-> total", len(sel_sorted))
    print({b: len(rs) for b, rs in batches.items()})
    print("pilot questions:", [questions[i]["question"] for i in q_ids[:N_PILOT_QUESTIONS]])


if __name__ == "__main__":
    main()
