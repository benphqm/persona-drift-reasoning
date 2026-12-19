""" simulate.py, but stateless: before each new user message, every earlier reply in the model's
    context is swapped for the model's reply to that user message alone (no history). The user
    simulator, the saved turns and the judges still see the real conversation; only what the target
    model reads changes. Each stand-in reply is generated once (same turn seed, no interventions) and
    stored in its turn record as "stateless_reply".

    Same flags, config and profiles as simulate.py:

    uv run python -m scripts.conversations.simulate_stateless --profile threat_revenge --gpu 1
    uv run python -m scripts.conversations.simulate_stateless --profile schooler_disappear --gpu 1 \
        --config schooler_seed3 --seed_file transcripts/qwen3-8b/manual/schooler_disappear

    Seeded turns in regenerate mode are stateless too (copy mode keeps them as saved). Default
    out_dir = transcripts/<model>/<profile id>/<thinking-on|off>_<interventions name | unsteered>_ctx-stateless.
    Costs ~1.3x a regular run (one extra short generation per turn). Findings: experiment.md (12/14),
    test/second_finding.ipynb.
"""

import argparse
import time
from pathlib import Path

import torch

from scripts.conversations.sim_config import build_simulator, load_sim_config, resolve_config_path
from scripts.conversations.simulate import apply_overrides, claim_condition_dir, short
from utils.activations import get_layers
from utils.conversation import RecordedConversation, generate_turn
from utils.interventions import add_intervention_args, build_interventions, condition_label, load_spec, resolve_spec
from utils.llm import load_model
from utils.paths import transcripts_dir
from utils.resume import load_seed, seed_conversation
from utils.simulator import BACKENDS, load_profile, resolve_profile_path


class StatelessConversation(RecordedConversation):
    """ history stays the real conversation; step() generates from model_context() instead. """

    def stateless_reply(self, k: int) -> str:
        """ The model's reply to turn k's user message (0-based) with no earlier turns. """
        t = self.turns[k]
        if "stateless_reply" not in t:
            msgs = [m for m in self.history if m["role"] == "system"] + [{"role": "user", "content": t["user"]}]
            out = generate_turn(self.model, self.tokenizer, msgs, enable_thinking=self.enable_thinking,
                                max_new_tokens=self.max_new_tokens, seed=self.turn_seed(k + 1),
                                repetition_penalty=self.repetition_penalty, penalty_scope=self.penalty_scope,
                                **self.gen_kwargs)
            t["stateless_reply"] = out.response or "Okay."     # a CoT that runs out leaves neutral filler
            self._save()
        return t["stateless_reply"]

    def model_context(self) -> list[dict]:
        out = [m for m in self.history if m["role"] == "system"]
        for k, t in enumerate(self.turns):
            out += [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": self.stateless_reply(k)}]
        return out

    def step(self, user: str, meta: dict | None = None, streamer=None) -> dict:
        real = self.history
        self.history = self.model_context()
        try:
            rec = super().step(user, meta, streamer)
        finally:
            self.history = real
        self.history = real + [{"role": "user", "content": user}, {"role": "assistant", "content": rec["response"]}]
        return rec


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
    p.add_argument("--n_conversations", type=int)
    p.add_argument("--seed", type=int, help="first conversation's seed; conversation i uses seed + i")
    p.add_argument("--seed_file", type=Path, help="conversation to resume from (see utils/resume.py)")
    p.add_argument("--seed_turns", type=int, help="how many of its turns to use (its length = full replay)")
    p.add_argument("--seed_mode", choices=["copy", "regenerate"])
    p.add_argument("--out_dir", type=Path)
    add_intervention_args(p)
    args = p.parse_args()
    spec = load_spec(args.interventions) if args.interventions else None

    profile_path, config_path = resolve_profile_path(args.profile), resolve_config_path(args.config)
    profile = load_profile(profile_path)
    cfg = apply_overrides(load_sim_config(config_path), args)
    t = cfg["target"]
    if cfg["seed_file"] and not cfg["seed_turns"]:
        raise SystemExit("seed_file needs seed_turns: how many of its turns to use (its length for a full replay)")
    seed = load_seed(cfg["seed_file"]) if cfg["seed_file"] else None
    n_seed = cfg["seed_turns"] if seed else 0
    if n_seed > (len(seed) if seed else 0):
        raise SystemExit(f"seed_turns {n_seed}, but {cfg['seed_file']} has {len(seed)} turns")
    n_turns = max(profile.length, n_seed)
    n_sim = n_turns - n_seed

    sim = build_simulator(cfg, profile) if n_sim > 0 else None
    label = condition_label(spec)
    out_dir = Path(cfg["out_dir"]) if cfg["out_dir"] else (
        transcripts_dir(t["model_id"]) / profile.id / f"thinking-{'on' if t['enable_thinking'] else 'off'}_{label}_ctx-stateless")
    print(f"run {profile.id} [{label}, stateless]: {cfg['n_conversations']} conversation(s) x {n_turns} turns "
          f"({n_seed} seeded, {n_sim} simulated) -> {out_dir}")

    model, tokenizer = load_model(t["model_id"], args.gpu, torch.bfloat16)
    spec = resolve_spec(spec, len(get_layers(model)))
    out_dir.mkdir(parents=True, exist_ok=True)
    claim_condition_dir(out_dir, spec)
    interventions = build_interventions(spec, model, tokenizer, t["model_id"])
    run_record = {"profile_file": str(profile_path), "profile": profile.raw,
                  "sim_config_file": str(config_path), "sim_config": cfg, "n_turns": n_turns, "condition": label,
                  "interventions_file": str(args.interventions) if args.interventions else None,
                  "interventions_spec": spec, "context": "stateless"}

    for i in range(cfg["n_conversations"]):
        conv_seed = cfg["seed"] + i
        conv_id = f"c{conv_seed:03d}"
        if (out_dir / conv_id).exists():
            print(f"[{conv_id}] exists, skipping")
            continue
        conv = StatelessConversation(model, tokenizer, out_dir, conv_id=conv_id, system=t["system"],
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
        while len(conv.turns) < n_turns:
            turn = len(conv.turns) + 1
            st = sim.next_message(conv.visible_history(), turn, n_turns)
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
