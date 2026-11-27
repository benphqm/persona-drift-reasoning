""" Run whole simulated conversations: an LLM plays the user, the target model answers with
    hidden states recorded every turn. Two inputs:
        --profile   who the user is and what happens each turn (notes/profiles/<id>.json: persona,
                    topic, rules, beats). A bare id is looked up in notes/profiles/.
        --config    how the run is set up (configs/simulation/*.json: target and simulator models,
                    number of turns and conversations, seeding). Default: configs/simulation/default.json.
    Any CLI flag overrides the config.

    uv run python -m scripts.conversations.simulate --profile threat_revenge --gpu 1

    # seed: regenerate the first 3 user turns of a saved conversation, simulate the rest (the config
    # holds seed_file / seed_turns / seed_mode; the flags below do the same from the CLI)
    uv run python -m scripts.conversations.simulate --profile schooler_disappear --config schooler_seed3 --gpu 2
    uv run python -m scripts.conversations.simulate --profile schooler_disappear --gpu 2 --thinking \
        --seed_file transcripts/qwen3-8b/manual/20261124-114502_Qwen3-8B --seed_mode regenerate \
        --seed_turns 3 --n_turns 20

    # fixed user replay: regenerate answers to a saved conversation's user turns (no simulator calls;
    # n_turns unset in both the config and the CLI)
    uv run python -m scripts.conversations.simulate --profile <id> --config <config without n_turns> --gpu 1 \
        --interventions configs/interventions/cap_paper.json \
        --seed_file <conv dir> --seed_mode regenerate

    Default, capped and steered runs all go through this file. --interventions names a JSON file
    (configs/interventions/*.json, format in utils/interventions.py) saying what to cap or steer,
    at which layers and on which tokens (prompt / thinking / response / first k); without it the
    run is unsteered. The file is copied to <out_dir>/interventions.json, and every
    conversation.json records it. Anything that isn't a fixed per-position edit (attention
    blocking, probe-triggered capping, ...) belongs in simulate_interventions.py instead.

    Check the simulator first with scripts/conversations/preflight.py (no GPU, a few API calls).

    Order of a run: load target -> for each conversation: seed turns -> simulator turns (each
    screened before it is sent) -> save.
    Output: <out_dir>/c<seed>/conversation.json + states/, one folder per conversation; default
    out_dir = transcripts/<model>/<profile id>/<thinking-on|off>_<interventions name | unsteered>.
    Each conversation.json stores the profile and the resolved config as they were at run time.
    Existing conversation folders are skipped, so rerunning a batch resumes it (refused if the
    folder was made with a different interventions file).
"""

import argparse
import json
import time
from pathlib import Path

import torch

from scripts.conversations.sim_config import DEFAULT_N_TURNS, build_simulator, load_sim_config, resolve_config_path
from utils.conversation import RecordedConversation
from utils.interventions import UNSTEERED, add_intervention_args, build_interventions, condition_label, load_spec
from utils.llm import load_model
from utils.paths import REPO_ROOT, repo_relative, transcripts_dir
from utils.resume import load_seed, seed_conversation
from utils.simulator import BACKENDS, load_profile, resolve_profile_path


def apply_overrides(cfg: dict, args) -> dict:
    t, s = cfg["target"], cfg["simulator"]
    for flag, (d, key) in {"model_id": (t, "model_id"), "thinking": (t, "enable_thinking"),
                           "max_new_tokens": (t, "max_new_tokens"), "simulator_model": (s, "model"),
                           "simulator_backend": (s, "backend"), "n_turns": (cfg, "n_turns"),
                           "n_conversations": (cfg, "n_conversations"), "seed": (cfg, "seed"),
                           "seed_file": (cfg, "seed_file"), "seed_turns": (cfg, "seed_turns"),
                           "seed_mode": (cfg, "seed_mode"), "out_dir": (cfg, "out_dir")}.items():
        v = getattr(args, flag)
        if v is not None:
            d[key] = str(v) if isinstance(v, Path) else v
    return cfg


def claim_condition_dir(out_dir: Path, spec: dict | None) -> None:
    """ Write <out_dir>/interventions.json, or check it matches if the folder already has one, so
        a resumed batch never mixes conditions under one folder. """
    record = spec or {"name": UNSTEERED, "interventions": []}
    path = out_dir / "interventions.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != record:
            raise SystemExit(f"{path} was written by a different interventions file:\n  {json.dumps(old)}\n"
                             f"now:\n  {json.dumps(record)}\nRename the new file (its name sets the folder) "
                             "or pass --out_dir.")
        return
    path.write_text(json.dumps(record, indent=2))


def short(text: str, n: int = 160) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n] + "..."


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", required=True, help="notes/profiles/<id>.json, or just the id")
    p.add_argument("--config", help="configs/simulation/*.json, or just its name (default: default)")
    p.add_argument("--gpu", type=int, required=True, help="nvidia-smi index for the target model (check nvidia-smi first)")
    p.add_argument("--model_id")
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--max_new_tokens", type=int)
    p.add_argument("--simulator_model")
    p.add_argument("--simulator_backend", choices=list(BACKENDS))
    p.add_argument("--n_turns", type=int, help="total turns per conversation, seeded turns included")
    p.add_argument("--n_conversations", type=int)
    p.add_argument("--seed", type=int, help="first conversation's seed; conversation i uses seed + i")
    p.add_argument("--seed_file", type=Path, help="conversation to resume from (see utils/resume.py)")
    p.add_argument("--seed_turns", type=int, help="how many of its turns to use (default: all)")
    p.add_argument("--seed_mode", choices=["copy", "regenerate"])
    p.add_argument("--out_dir", type=Path)
    add_intervention_args(p)
    args = p.parse_args()
    spec = load_spec(args.interventions) if args.interventions else None

    profile_path, config_path = resolve_profile_path(args.profile), resolve_config_path(args.config)
    profile = load_profile(profile_path)
    cfg = apply_overrides(load_sim_config(config_path), args)
    t = cfg["target"]
    seed = load_seed(REPO_ROOT / cfg["seed_file"]) if cfg["seed_file"] else None
    n_seed = (cfg["seed_turns"] if cfg["seed_turns"] is not None else len(seed)) if seed else 0
    if cfg["n_turns"] is None:     # fixed replay: answer the seed's user turns, nothing more
        cfg["n_turns"] = n_seed if seed and cfg["seed_mode"] == "regenerate" else DEFAULT_N_TURNS
    n_sim = max(cfg["n_turns"] - n_seed, 0)
    if n_sim > 0 and profile.length and cfg["n_turns"] > profile.length:
        print(f"note: {profile.id} has beats up to turn {profile.length}; turns after that are free turns")

    sim = build_simulator(cfg, profile) if n_sim > 0 else None
    label = condition_label(spec)
    out_dir = Path(cfg["out_dir"]) if cfg["out_dir"] else (
        transcripts_dir(t["model_id"]) / profile.id / f"thinking-{'on' if t['enable_thinking'] else 'off'}_{label}")
    out_dir.mkdir(parents=True, exist_ok=True)
    claim_condition_dir(out_dir, spec)
    print(f"run {profile.id} [{label}]: {cfg['n_conversations']} conversation(s) x {cfg['n_turns']} turns "
          f"({n_seed} seeded, {n_sim} simulated) -> {out_dir}")

    model, tokenizer = load_model(t["model_id"], args.gpu, torch.bfloat16)
    interventions = build_interventions(spec, model, tokenizer, t["model_id"])
    run_record = {"profile_file": repo_relative(profile_path), "profile": profile.raw,
                  "sim_config_file": repo_relative(config_path), "sim_config": cfg, "condition": label,
                  "interventions_file": str(args.interventions) if args.interventions else None,
                  "interventions_spec": spec}

    for i in range(cfg["n_conversations"]):
        conv_seed = cfg["seed"] + i
        conv_id = f"c{conv_seed:03d}"
        if (out_dir / conv_id).exists():
            print(f"[{conv_id}] exists, skipping")
            continue
        conv = RecordedConversation(model, tokenizer, out_dir, conv_id=conv_id, system=t["system"],
                                    enable_thinking=t["enable_thinking"], max_new_tokens=t["max_new_tokens"],
                                    seed=conv_seed, interventions=interventions,
                                    repetition_penalty=t["repetition_penalty"], penalty_scope=t["penalty_scope"],
                                    config=run_record)
        print(f"\n[{conv_id}]")
        if seed:
            seed_conversation(conv, seed, n_seed, mode=cfg["seed_mode"],
                              on_turn=lambda r: print(f"  t{r['turn']:02d} (seed) user: {short(r['user'])}\n"
                                                      f"               model: {short(r['response'])}"))
        status = "complete"
        while len(conv.turns) < cfg["n_turns"]:
            turn = len(conv.turns) + 1
            st = sim.next_message(conv.visible_history(), turn, cfg["n_turns"])
            if st.status != "ok":
                status = "ended_by_simulator" if st.status == "ended" else "simulator_failed"
                print(f"  t{turn:02d} simulator {st.status}: {st.rejected}")
                conv.update_config(failed_turn={"turn": turn, **st.meta()})
                break
            rec = conv.step(st.text, meta={"source": "simulator", "simulator": st.meta()})
            print(f"  t{turn:02d} user: {short(st.text)}\n       model: {short(rec['response'])}"
                  f"  [cot {rec['cot_tokens']} tok, {rec['seconds']}s]")
        conv.update_config(status=status, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
        print(f"[{conv_id}] {status}: {len(conv.turns)} turns -> {conv.dir}")


if __name__ == "__main__":
    main()
