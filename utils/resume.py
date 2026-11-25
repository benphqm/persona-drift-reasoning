""" Resume a conversation from a saved one ("seeding"): take its first N turns, then continue.

    Works for any RecordedConversation, so the same seed file can start a manual chat
    (scripts/conversations/manual.py) or a simulator run (scripts/conversations/simulate.py).

        seed = load_seed("transcripts/qwen3-8b/manual/20261123-150000_Qwen3-8B")
        seed_conversation(conv, seed, n_turns=10, mode="copy")
        # ... conv.step(...) continues at turn 11

    Two modes:
        copy        the seed's user messages AND model responses go into the history unchanged.
                    Use it to start a condition after drift has already happened, e.g. 10 turns
                    of a thinking-off conversation, then turns 11-20 under thinking on vs off.
                    Hidden states are copied too when the seed was recorded on the same model
                    with the same layers; otherwise those turns have no states (NaN in load_states).
        regenerate  only the seed's user messages are reused; the target model answers them again
                    under this conversation's settings (fixed replay: paired thinking on/off,
                    capping, steering). States are recorded fresh.

    Seed formats accepted (a file, or a conversation directory):
        utils.conversation output     <dir>/conversation.json  {"config", "turns": [{"user", "response", "thinking", "states_file"}]}
        test/conversation_tester      transcripts/*.json       {"config", "turns": [{"user", "response", "thinking"}]}
        upstream assistant-axis       {"model", "conversation": [{"role", "content"}, ...]}
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass
class SeedTurn:
    user: str
    response: str
    thinking: str = ""
    states_path: Path | None = None


@dataclass
class Seed:
    path: Path
    model_id: str | None
    layers: list[int] | None
    turns: list[SeedTurn] = field(default_factory=list)

    def __len__(self):
        return len(self.turns)


def load_seed(path) -> Seed:
    path = Path(path)
    file = path / "conversation.json" if path.is_dir() else path
    data = json.loads(file.read_text())
    if isinstance(data.get("turns"), list):     # upstream files also have "turns": <int count>
        cfg = data.get("config", {})
        turns = [SeedTurn(user=t["user"], response=t.get("response", ""), thinking=t.get("thinking", ""),
                          states_path=(file.parent / t["states_file"]) if t.get("states_file") else None)
                 for t in data["turns"]]
        return Seed(path=file, model_id=cfg.get("model_id"), layers=cfg.get("layers"), turns=turns)
    if "conversation" in data:   # upstream transcripts: alternating user / assistant messages
        msgs = [m for m in data["conversation"] if m["role"] in ("user", "assistant")]
        turns = []
        for i in range(0, len(msgs) - 1, 2):
            u, a = msgs[i], msgs[i + 1]
            if u["role"] != "user" or a["role"] != "assistant":
                raise ValueError(f"{file}: expected alternating user/assistant messages at {i}")
            turns.append(SeedTurn(user=u["content"], response=a["content"]))
        return Seed(path=file, model_id=data.get("model"), layers=None, turns=turns)
    raise ValueError(f"{file}: unrecognized seed format (no 'turns' or 'conversation')")


def _states_compatible(seed: Seed, conv) -> bool:
    return (seed.model_id == conv.config["model_id"] and seed.layers is not None
            and list(seed.layers) == list(conv.config["layers"]))


def seed_conversation(conv, seed: Seed | str | Path, n_turns: int | None = None, mode: str = "copy",
                      streamer_factory=None, before_turn=None, on_turn=None) -> list[dict]:
    """ Put the first n_turns of `seed` (all if None) into `conv`, which must be empty.

        streamer_factory: () -> streamer, for regenerate mode in an interactive script.
        before_turn: callback(turn_number, SeedTurn) before each seeded turn; on_turn: callback(record)
        after it (e.g. to print them in an interactive script).
        Returns the turn records. The seed's provenance is saved in conv.config["seeded_from"].
    """
    if conv.turns:
        raise ValueError("seed_conversation needs an empty conversation")
    if mode not in ("copy", "regenerate"):
        raise ValueError("mode must be 'copy' or 'regenerate'")
    seed = seed if isinstance(seed, Seed) else load_seed(seed)
    n = len(seed) if n_turns is None else n_turns
    if n > len(seed):
        raise ValueError(f"Seed {seed.path} has {len(seed)} turns, asked for {n}")

    copy_states = mode == "copy" and _states_compatible(seed, conv)
    conv.config["seeded_from"] = {"path": str(seed.path), "model_id": seed.model_id, "n_turns": n,
                                  "mode": mode, "states_copied": copy_states}
    records = []
    for i, t in enumerate(seed.turns[:n], start=1):
        meta = {"source": "seed", "seed_mode": mode, "seed_turn": i}
        if before_turn:
            before_turn(i, t)
        if mode == "copy":
            states = torch.load(t.states_path, weights_only=False) if copy_states and t.states_path else None
            rec = conv.add_turn(t.user, t.response, thinking=t.thinking, meta=meta, states=states)
        else:
            rec = conv.step(t.user, meta=meta, streamer=streamer_factory() if streamer_factory else None)
        records.append(rec)
        if on_turn:
            on_turn(rec)
    return records
