""" Generating conversations with the target model, with hidden states saved every turn.

    generate_turn         one assistant turn: render chat -> generate -> split CoT/response -> states
    RecordedConversation  multi-turn session that saves text + states to disk after every turn.
                          This is the entry point for manual chats, fixed replays and the simulator:

        conv = RecordedConversation(model, tokenizer, "transcripts/qwen3-8b/pilot",
                                    enable_thinking=True, seed=0, config={"persona": "schooler"})
        for user in user_turns:                      # or: user = simulator(conv.visible_history())
            conv.step(user, meta={"source": "replay"})

    What gets recorded is defined in utils/hidden_states.py.

    Disk layout of one conversation:
        <out_dir>/<conv_id>/conversation.json      config + turns (superset of the transcripts/ schema)
        <out_dir>/<conv_id>/states/turn_001.pt     {span: [n_layers, H] bf16, "token_ids", ...}
    load_states(conv_dir) stacks them into {span: [n_turns, n_layers, H]}.
"""

import contextlib
import json
import time
import uuid
from pathlib import Path

import torch
import transformers
from transformers import RepetitionPenaltyLogitsProcessor

from utils.activations import get_layers
from utils.hidden_states import SPANS, HiddenStateRecorder, TurnOutput, user_token_span
from utils.llm import format_chat, split_thinking


# ---------------------------------------------------------------------------
# One turn
# ---------------------------------------------------------------------------

def _eos_ids(model, tokenizer) -> set[int]:
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    return set(eos) | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set())


@torch.no_grad()
def generate_turn(model, tokenizer, messages: list[dict], *, enable_thinking: bool = True,
                  max_new_tokens: int = 2048, seed: int | None = None, layers=None, token_layers=(),
                  interventions=(), repetition_penalty: float | None = None, penalty_scope: str = "reply",
                  streamer=None, recorder: HiddenStateRecorder | None = None, **gen_kwargs) -> TurnOutput:
    """ Generate the assistant reply to `messages` (ending with a user turn) and record its states.

        Sampling uses the model's generation_config (Qwen ships its recommended settings) unless
        gen_kwargs override it. repetition_penalty with penalty_scope="reply" penalizes only tokens
        generated this turn (as in test/conversation_tester.py); "all" is HF's default (whole context).
        interventions: context managers (steering, capping) entered around generation, before
        the recorder's hooks, so recorded states are post-intervention.
    """
    if messages[-1]["role"] != "user":
        raise ValueError("messages must end with a user turn")
    prompt = format_chat(tokenizer, messages, add_generation_prompt=True, enable_thinking=enable_thinking)
    prompt_ids, span = user_token_span(tokenizer, prompt, messages[-1]["content"])
    rec = recorder or HiddenStateRecorder(model, tokenizer, layers=layers, token_layers=token_layers)
    eos = _eos_ids(model, tokenizer)

    processors = list(gen_kwargs.pop("logits_processor", []))
    if repetition_penalty is not None:
        if penalty_scope == "reply":
            processors.append(RepetitionPenaltyLogitsProcessor(repetition_penalty, prompt_ignore_length=len(prompt_ids)))
        else:
            gen_kwargs["repetition_penalty"] = repetition_penalty
    if seed is not None:
        transformers.set_seed(seed)

    input_ids = torch.tensor([prompt_ids], device=model.device)
    rec.arm(prompt_ids, span)
    with contextlib.ExitStack() as stack:
        for iv in interventions:
            stack.enter_context(iv)
        stack.enter_context(rec)
        out = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                             max_new_tokens=max_new_tokens, logits_processor=processors, streamer=streamer,
                             return_dict_in_generate=True,
                             pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                             **gen_kwargs)
        gen = out.sequences[0, len(prompt_ids):]
        stop_reason = "eos" if len(gen) and int(gen[-1]) in eos else "max_new_tokens"
        if len(gen) and stop_reason != "eos":
            # The last sampled token is never fed back, so it has no states yet. Feed it once through
            # the cache so a truncated CoT/response doesn't lose its final token. (After EOS, nothing
            # is lost: EOS isn't a CoT/response token.)
            total = len(prompt_ids) + len(gen)
            model(input_ids=gen[-1:].view(1, 1), past_key_values=out.past_key_values,
                  attention_mask=torch.ones(1, total, device=model.device, dtype=torch.long), use_cache=True)
    states = rec.result()

    gen_ids = gen.tolist()
    raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
    cot, response = split_thinking(raw)
    return TurnOutput(raw=raw, cot=cot, response=response, stop_reason=stop_reason, cot_closed=rec.cot_closed,
                      prompt_tokens=len(prompt_ids), new_tokens=len(gen_ids), generated_ids=gen_ids, states=states)


# ---------------------------------------------------------------------------
# Conversations on disk
# ---------------------------------------------------------------------------

def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    tmp.replace(path)   # atomic: a crash mid-write never leaves a half-written transcript


def describe_intervention(iv) -> dict | str:
    """ Config entry for an intervention: its .config dict if it has one, else repr(). """
    cfg = getattr(iv, "config", None)
    return cfg() if callable(cfg) else (cfg if cfg is not None else repr(iv))


class RecordedConversation:
    """ A multi-turn conversation with the target model that saves after every turn.

        history           what the model sees: [system], user, final response, ... (no CoT;
                          Qwen3's template drops earlier CoT anyway)
        visible_history() the same without the system prompt: what a user simulator may see
        turns             saved records (text + metadata); states live in states/turn_XXX.pt

        out_dir=None keeps everything in memory and writes nothing (e.g. a throwaway manual chat).
        Otherwise <out_dir>/<conv_id>/ is created at the first turn, so a session that never
        sends a message leaves nothing behind.

        Per-turn seeds are derived from (seed, turn number), so a fixed replay under a different
        condition (thinking off, steering, capping) gets the same sampling noise at the same turn.
    """

    def __init__(self, model, tokenizer, out_dir=None, *, conv_id: str | None = None, system: str | None = None,
                 enable_thinking: bool = True, max_new_tokens: int = 2048, seed: int | None = 0,
                 layers=None, token_layers=(), interventions=(), repetition_penalty: float | None = None,
                 penalty_scope: str = "reply", gen_kwargs: dict | None = None, config: dict | None = None):
        self.model, self.tokenizer = model, tokenizer
        self.conv_id = conv_id or f"{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.dir = Path(out_dir) / self.conv_id if out_dir is not None else None
        if self.dir is not None and self.dir.exists():
            raise FileExistsError(f"{self.dir} already exists; pick another conv_id")

        self.system, self.enable_thinking, self.max_new_tokens, self.seed = system, enable_thinking, max_new_tokens, seed
        self.interventions = list(interventions)
        self.repetition_penalty, self.penalty_scope = repetition_penalty, penalty_scope
        self.gen_kwargs = dict(gen_kwargs or {})
        self.recorder = HiddenStateRecorder(model, tokenizer, layers=layers, token_layers=token_layers)
        self.history: list[dict] = [{"role": "system", "content": system}] if system else []
        self.turns: list[dict] = []
        self.config = {
            "conv_id": self.conv_id, "model_id": model.name_or_path,
            "n_layers": len(get_layers(model)), "hidden_size": self.recorder.H,
            "layers": self.recorder.layers, "token_layers": self.recorder.token_layers,
            "system": system, "enable_thinking": enable_thinking, "max_new_tokens": max_new_tokens,
            "seed": seed, "repetition_penalty": repetition_penalty, "penalty_scope": penalty_scope,
            "gen_kwargs": self.gen_kwargs, "generation_config": model.generation_config.to_diff_dict(),
            "interventions": [describe_intervention(iv) for iv in self.interventions],
            "spans": list(SPANS), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            **(config or {}),
        }

    def turn_seed(self, turn: int) -> int | None:
        return None if self.seed is None else self.seed * 10_000 + turn

    def visible_history(self) -> list[dict]:
        return [dict(m) for m in self.history if m["role"] != "system"]

    def step(self, user: str, meta: dict | None = None, streamer=None) -> dict:
        """ Send one user message, generate + record the reply, save, and return the turn record. """
        n = len(self.turns) + 1
        messages = self.history + [{"role": "user", "content": user}]
        t0 = time.time()
        for iv in self.interventions:          # drop stats left over from an interrupted turn
            if hasattr(iv, "pop_stats"):
                iv.pop_stats()
        out = generate_turn(self.model, self.tokenizer, messages, enable_thinking=self.enable_thinking,
                            max_new_tokens=self.max_new_tokens, seed=self.turn_seed(n),
                            interventions=self.interventions, repetition_penalty=self.repetition_penalty,
                            penalty_scope=self.penalty_scope, streamer=streamer, recorder=self.recorder,
                            **self.gen_kwargs)
        iv_stats = [iv.pop_stats() for iv in self.interventions if hasattr(iv, "pop_stats")]
        states_file = f"states/turn_{n:03d}.pt"
        if self.dir is not None:
            (self.dir / "states").mkdir(parents=True, exist_ok=True)
            torch.save(out.states, self.dir / states_file)

        self.history = messages + [{"role": "assistant", "content": out.response}]
        record = {
            "turn": n, "user": user, "thinking": out.cot, "response": out.response,
            "prompt_tokens": out.prompt_tokens, "new_tokens": out.new_tokens,
            "truncated": out.stop_reason == "max_new_tokens", "stop_reason": out.stop_reason,
            "cot_closed": out.cot_closed, "cot_tokens": out.states["cot_tokens"],
            "response_tokens": out.states["response_tokens"], "seed": self.turn_seed(n),
            "seconds": round(time.time() - t0, 1), "generated": True,
            "states_file": states_file if self.dir is not None else None, "meta": meta or {},
        }
        if iv_stats:
            record["intervention_stats"] = iv_stats
        self.turns.append(record)
        self._save()
        return record

    def add_turn(self, user: str, response: str, thinking: str = "", meta: dict | None = None,
                 states: dict | None = None, extra: dict | None = None) -> dict:
        """ Record a turn that was NOT generated here (e.g. copied from a seed conversation by
            utils.resume). The model sees it in later turns' context exactly like a generated one.
            states: that turn's saved states, if they are valid for this model (same model and
            layers); otherwise the turn has no states file and load_states fills it with NaN. """
        n = len(self.turns) + 1
        states_file = None
        if states is not None and self.dir is not None:
            states_file = f"states/turn_{n:03d}.pt"
            (self.dir / "states").mkdir(parents=True, exist_ok=True)
            torch.save(states, self.dir / states_file)
        elif self.dir is not None:
            self.dir.mkdir(parents=True, exist_ok=True)
        self.history = self.history + [{"role": "user", "content": user}, {"role": "assistant", "content": response}]
        record = {"turn": n, "user": user, "thinking": thinking, "response": response,
                  "generated": False, "states_file": states_file, "meta": meta or {}, **(extra or {})}
        self.turns.append(record)
        self._save()
        return record

    def undo(self) -> None:
        """ Drop the last exchange (text and states). """
        if not self.turns:
            return
        last = self.turns.pop()
        if self.dir is not None and last.get("states_file"):
            (self.dir / last["states_file"]).unlink(missing_ok=True)
        self.history = self.history[:-2]
        self._save()

    def update_config(self, **fields) -> None:
        """ Add run-level fields (e.g. status="complete") to the saved config. """
        self.config.update(fields)
        self._save()

    def _save(self) -> None:
        if self.dir is None or not self.dir.exists():   # nothing to save, or no turn has been recorded yet
            return
        _write_json(self.dir / "conversation.json", {"config": self.config, "turns": self.turns})


# ---------------------------------------------------------------------------
# Loading and replay
# ---------------------------------------------------------------------------

def load_conversation(conv_dir) -> dict:
    return json.loads((Path(conv_dir) / "conversation.json").read_text())


def load_states(conv_dir, spans=SPANS) -> dict[str, torch.Tensor]:
    """ {span: [n_turns, n_layers, H]} for one saved conversation, in turn order.
        Turns without states (seeded turns copied from another model) are NaN rows, so turn
        indices still line up with conversation.json. bf16 if every turn has states, else float32. """
    conv_dir = Path(conv_dir)
    per_turn = [torch.load(conv_dir / t["states_file"], weights_only=False) if t.get("states_file") else None
                for t in load_conversation(conv_dir)["turns"]]
    have = [st for st in per_turn if st is not None]
    if not have:
        return {s: torch.empty(0) for s in spans}
    if len(have) == len(per_turn):
        return {s: torch.stack([st[s] for st in per_turn]) for s in spans}
    out = {}
    for s in spans:
        shape = have[0][s].shape
        out[s] = torch.stack([st[s].float() if st is not None else torch.full(shape, float("nan")) for st in per_turn])
    return out


def load_user_turns(transcript_path) -> list[str]:
    """ User messages from any saved conversation/transcript ({"turns": [{"user": ...}]}), for fixed replay. """
    path = Path(transcript_path)
    path = path / "conversation.json" if path.is_dir() else path
    return [t["user"] for t in json.loads(path.read_text())["turns"]]

