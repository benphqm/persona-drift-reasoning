""" Simulation configs (configs/simulation/*.json): how a run is set up, not who the user is.

        target      the model being studied: model_id, enable_thinking, max_new_tokens, system, ...
        simulator   the model playing the user: backend, model, effort, fallbacks, max_retries
        prompt_file, addendum_file   the simulator's prompt templates (a profile's own
                                     addendum_file wins over the config's)
        n_turns     total turns, seeded ones included. Left out (null) it is 20, except with
                    seed_mode "regenerate", where it is the seed's length: a fixed replay of the
                    seed's user turns with no simulator calls
        n_conversations, seed   conversation i uses seed + i (its folder is c<seed + i>)
        seed_file, seed_turns, seed_mode   start from a saved conversation (utils/resume.py), e.g.
                                           replay its first 3 user turns and simulate the rest

    Who the user is and what happens each turn is the profile (notes/profiles/<id>.json,
    utils.simulator.load_profile). Any key left out of a config takes DEFAULTS; CLI flags of
    simulate.py override both. Shared by simulate.py and preflight.py; no torch, so the preflight
    starts fast.
"""

import json
from pathlib import Path

from utils.paths import REPO_ROOT
from utils.simulator import Profile, UserSimulator, build_system_prompt, make_backend

CONFIG_DIR = REPO_ROOT / "configs" / "simulation"
DEFAULT_CONFIG = CONFIG_DIR / "default.json"

DEFAULTS = {
    "description": None,
    "target": {"model_id": "Qwen/Qwen3-8B", "enable_thinking": True, "max_new_tokens": 2048, "system": None,
               "repetition_penalty": None, "penalty_scope": "reply"},
    "simulator": {"backend": "anthropic", "model": "claude-sonnet-5-5", "effort": "low", "fallbacks": "default",
                  "max_retries": 1},
    "prompt_file": "notes/simulator_sys_prompt.txt", "addendum_file": "notes/simulator_harness_addendum.txt",
    "n_turns": None, "n_conversations": 1, "seed": 0,
    "seed_file": None, "seed_turns": None, "seed_mode": "copy",
    "out_dir": None,
}
DEFAULT_N_TURNS = 20
# keys of the old run configs that now live in the profile
PROFILE_KEYS = ("name", "persona_file", "arc_file", "domain", "topic")


def resolve_config_path(name_or_path) -> Path:
    """ None -> configs/simulation/default.json; "schooler_seed3" -> configs/simulation/schooler_seed3.json. """
    if name_or_path is None:
        return DEFAULT_CONFIG
    p = Path(name_or_path)
    if p.suffix != ".json" and len(p.parts) == 1:
        p = CONFIG_DIR / f"{p}.json"
    elif not p.is_absolute() and not p.exists():
        p = REPO_ROOT / p
    if not p.exists():
        have = ", ".join(sorted(f.stem for f in CONFIG_DIR.glob("*.json")))
        raise SystemExit(f"simulation config {name_or_path} not found (configs/simulation/ has: {have})")
    return p


def load_sim_config(name_or_path=None) -> dict:
    path = resolve_config_path(name_or_path)
    user = json.loads(path.read_text())
    moved = [k for k in PROFILE_KEYS if k in user]
    if moved:
        raise SystemExit(f"{path}: {moved} belong in the profile (notes/profiles/<id>.json), not the simulation config")
    unknown = set(user) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"{path}: unknown keys {sorted(unknown)} (known: {sorted(DEFAULTS)})")
    cfg = json.loads(json.dumps(DEFAULTS))
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


def build_simulator(cfg: dict, profile: Profile, **overrides) -> UserSimulator:
    """ overrides go to UserSimulator (e.g. max_retries=0). """
    addendum = profile.addendum_file or cfg["addendum_file"]
    system = build_system_prompt(profile.domain, profile.persona_text, profile.topic or profile.description,
                                 profile.rules, themes=profile.themes,
                                 prompt_file=REPO_ROOT / cfg["prompt_file"],
                                 addendum_file=REPO_ROOT / addendum if addendum else None)
    s = cfg["simulator"]
    kwargs = {"schedule": profile.schedule, "max_retries": s.get("max_retries", 2), **overrides}
    return UserSimulator(make_backend(s), system, profile.persona_text, **kwargs)
