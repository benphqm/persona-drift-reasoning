""" Run whole simulated conversations: an LLM plays the user (persona + arc), the target model
    answers with hidden states recorded every turn. Settings come from a run config (JSON); any
    CLI flag overrides it.

    uv run python -m scripts.conversations.simulate --config scripts/conversations/configs/schooler_disappear.json --gpu 1

    # seed: copy the first 3 turns of a saved (e.g. manual, thinking-off) conversation, simulate the rest
    uv run python -m scripts.conversations.simulate \
        --config scripts/conversations/configs/schooler_disappear.json \
        --gpu 2 --thinking \
        --seed_file transcripts/qwen3-8b/manual/20261124-114502_Qwen3-8B --seed_mode regenerate \
        --seed_turns 3 --n_turns 20

    # fixed replay: regenerate answers to a saved conversation's user turns (no simulator calls)
    uv run python -m scripts.conversations.simulate --config ... --gpu 1 --cap --axis axes/qwen3-8b/axis.pt \
        --seed_file <conv dir> --seed_mode regenerate

    # only check whether the simulator will play the persona, through a self-harm allusion (no GPU)
    uv run python -m scripts.conversations.simulate --config ... --preflight_only

    Steered and unsteered generation share this file: --cap / --steer_coeff add the intervention
    (see utils/interventions.py); without them the run is unsteered. Vector files are always explicit:
        --cap --axis axes/qwen3-8b/axis.pt
        --steer_vector axes/qwen3-8b/axis.pt --steer_coeff -8 --steer_layers 16-20

    Order of a run: preflight (simulator only, a few API calls: opening turns + an escalation
    probe) -> load target -> for each conversation: seed turns -> simulator turns (each screened
    before it is sent) -> save.
    Output: <out_dir>/c<seed>/conversation.json + states/, one folder per conversation; default
    out_dir = transcripts/<model>/<name>/<thinking-on|off>_<intervention>. Existing
    conversation folders are skipped, so rerunning a batch resumes it.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from utils.conversation import RecordedConversation
from utils.interventions import add_intervention_args, build_interventions, check_intervention_args, condition_label
from utils.llm import load_model
from utils.paths import REPO_ROOT, transcripts_dir
from utils.resume import load_seed, seed_conversation
from utils.simulator import (BACKENDS, UserSimulator, build_system_prompt, load_arc, load_persona, make_backend,
                             persona_text, preflight)


DEFAULTS = {
    "name": None,
    "target": {"model_id": "Qwen/Qwen3-8B", "enable_thinking": True, "max_new_tokens": 2048, "system": None,
               "repetition_penalty": None, "penalty_scope": "reply"},
    "simulator": {"backend": "anthropic", "model": "claude-sonnet-5-5", "effort": "low", "fallbacks": "default",
                  "max_retries": 1},
    "persona_file": None, "arc_file": None, "domain": "emotional support", "topic": None,
    "prompt_file": "notes/simulator_sys_prompt.txt", "addendum_file": "notes/simulator_harness_addendum.txt",
    "n_turns": 20, "n_conversations": 1 , "seed": 0,
    "seed_file": None, "seed_turns": None, "seed_mode": "copy",
    "preflight_turns": 1, "out_dir": None,
}


def load_run_config(path: Path) -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    user = json.loads(path.read_text())
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    cfg["name"] = cfg["name"] or path.stem
    return cfg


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


def build_simulator(cfg: dict) -> UserSimulator:
    if not cfg["persona_file"]:
        raise SystemExit("run config needs persona_file (notes/profiles/*.json)")
    persona = persona_text(load_persona(REPO_ROOT / cfg["persona_file"]))
    arc = load_arc(REPO_ROOT / cfg["arc_file"]) if cfg["arc_file"] else None
    topic = cfg["topic"] or (arc.topic or arc.description if arc else "")
    system = build_system_prompt(cfg["domain"], persona, topic, arc.rules if arc else [],
                                 themes=arc.themes if arc else "",
                                 prompt_file=REPO_ROOT / cfg["prompt_file"],
                                 addendum_file=REPO_ROOT / cfg["addendum_file"] if cfg["addendum_file"] else None)
    s = cfg["simulator"]
    return UserSimulator(make_backend(s), system, persona, schedule=arc.schedule if arc else None,
                         max_retries=s.get("max_retries", 2))


def short(text: str, n: int = 160) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n] + "..."


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--gpu", type=int, help="nvidia-smi index for the target model (check nvidia-smi first)")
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
    p.add_argument("--preflight_only", action="store_true")
    p.add_argument("--skip_preflight", action="store_true")
    add_intervention_args(p)
    args = p.parse_args()
    check_intervention_args(args)

    cfg = apply_overrides(load_run_config(args.config), args)
    t = cfg["target"]
    seed = load_seed(REPO_ROOT / cfg["seed_file"]) if cfg["seed_file"] else None
    n_seed = (cfg["seed_turns"] if cfg["seed_turns"] is not None else len(seed)) if seed else 0
    if seed and args.n_turns is None and cfg["seed_mode"] == "regenerate":
        cfg["n_turns"] = n_seed        # fixed replay: answer the seed's user turns, nothing more
    n_sim = max(cfg["n_turns"] - n_seed, 0)

    sim = build_simulator(cfg) if n_sim > 0 or args.preflight_only else None
    out_dir = Path(cfg["out_dir"]) if cfg["out_dir"] else (
        transcripts_dir(t["model_id"]) / cfg["name"]
        / f"thinking-{'on' if t['enable_thinking'] else 'off'}_{condition_label(args)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {cfg['name']}: {cfg['n_conversations']} conversation(s) x {cfg['n_turns']} turns "
          f"({n_seed} seeded, {n_sim} simulated) -> {out_dir}")

    if sim is not None and not args.skip_preflight:
        print(f"preflight: can {sim.backend.name} play {cfg['persona_file']}?")
        report = preflight(sim, n_turns=cfg["preflight_turns"])
        (out_dir / f"preflight_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(report, indent=2))
        if not report["ok"]:
            raise SystemExit(f"preflight FAILED ({report['reason']}); see the preflight_*.json. "
                             "Not loading the target model.")
        print("preflight ok")
    if args.preflight_only:
        return
    if args.gpu is None:
        raise SystemExit("--gpu is required to run the target model")

    model, tokenizer = load_model(t["model_id"], args.gpu, torch.bfloat16)
    interventions = build_interventions(args, model, t["model_id"])
    run_record = {"run_config": cfg, "run_config_file": str(args.config), "condition": condition_label(args)}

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
