""" Hidden-state recording during generation (HF, batch size 1).

    HiddenStateRecorder   hooks only: per-turn span means at every layer, optional per-token states
    TurnOutput            one generated turn: text, stop reason, token counts, and its states

    Generation and saving to disk live in utils/conversation.py.

    Spans recorded per turn (decoder-layer outputs = post-MLP residual stream, same convention as
    utils/activations.py, so axis[l] lines up with states[..., l, :]):

        user_last      last token of the user's message text (risk probe, Q2)
        user_mean      mean over the user's message tokens
        prompt_last    last prompt token (end of the assistant header / empty think block)
        cot_mean       mean over CoT tokens (between <think> and </think>)
        response_mean  mean over final-response tokens (drift, Q1)

    Leading/trailing whitespace-only tokens are left out of the CoT and response means, matching
    split_thinking's .strip(). In particular the "\\n\\n" after </think> is not a response token,
    which matches the axis extraction (thinking off, where that "\\n\\n" is part of the prompt).
"""

from dataclasses import dataclass, field

import torch

from utils.activations import get_layers

SPANS = ("user_last", "user_mean", "prompt_last", "cot_mean", "response_mean")


@dataclass
class TurnOutput:
    raw: str                     # decoded generation, <think> tags included
    cot: str
    response: str
    stop_reason: str             # "eos" | "max_new_tokens"
    cot_closed: bool             # False if the turn ended inside the CoT
    prompt_tokens: int
    new_tokens: int
    generated_ids: list[int]
    states: dict = field(repr=False)   # HiddenStateRecorder.result()


def user_token_span(tokenizer, prompt: str, user_text: str) -> tuple[list[int], tuple[int, int]]:
    """ Tokenize the rendered prompt and find the [start, end) token positions of the last
        occurrence of the user's text (templates may trim it, so the stripped text is searched). """
    needle = user_text.strip()
    if not needle:
        raise ValueError("Empty user message")
    c_end = prompt.rfind(needle)
    if c_end < 0:
        raise ValueError("User message not found verbatim in the rendered prompt (template rewrote it?)")
    c_start, c_end = c_end, c_end + len(needle)
    enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)   # template adds BOS itself
    pos = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < c_end and b > c_start]
    return enc["input_ids"], (pos[0], pos[-1] + 1)


class HiddenStateRecorder:
    """ Context manager that records span activations at every (or the given) decoder layer.

        Usage (utils.conversation.generate_turn does all of this):
            rec = HiddenStateRecorder(model, tokenizer)
            rec.arm(prompt_ids, user_span)          # before each generation
            with rec:
                model.generate(...)
            states = rec.result()

        The first forward call after arm() must be the full prompt (prefill); every later call
        must feed one token (decode). A pre-hook on the embedding layer reads each fed token id
        and labels it; the layer hooks then add that position's state into running sums, so
        memory stays at a few [n_layers, H] buffers no matter how long the CoT is.

        Hooks are registered on __enter__. Enter steering/capping hooks *before* this one: forward
        hooks run in registration order, so the recorder then sees the post-intervention output.
    """

    def __init__(self, model, tokenizer, layers=None, token_layers=()):
        self.model, self.tokenizer = model, tokenizer
        all_layers = get_layers(model)
        self.layer_modules = all_layers
        self.layers = list(range(len(all_layers))) if layers is None else list(layers)
        self.token_layers = list(token_layers)
        missing = set(self.token_layers) - set(self.layers)
        if missing:
            raise ValueError(f"token_layers {sorted(missing)} must also be in layers")
        self.H = model.config.get_text_config().hidden_size
        self.store = model.get_input_embeddings().weight.device

        vocab = tokenizer.get_vocab()
        self.think_start = vocab.get("<think>")
        self.think_end = vocab.get("</think>")
        self.special = set(tokenizer.all_special_ids)
        self._ws_cache: dict[int, bool] = {}
        self.handles = []
        self.armed = False

    # -- per-turn state ------------------------------------------------------

    def arm(self, prompt_ids: list[int], user_span: tuple[int, int]):
        """ Reset for a new generation. user_span = [start, end) token positions of the user text. """
        L, H, dev = len(self.layers), self.H, self.store
        self.prompt_len = len(prompt_ids)
        self.user_span = user_span
        self.phase = "prefill"
        # The template may already open the CoT (some thinking templates end the prompt with <think>).
        self.segment = "cot" if prompt_ids and prompt_ids[-1] == self.think_start else "pre"
        self.prefill = {name: torch.zeros(L, H, device=dev) for name in ("user_last", "user_mean", "prompt_last")}
        self.sums = {seg: torch.zeros(L, H, device=dev) for seg in ("cot", "response")}
        self.pending = torch.zeros(L, H, device=dev)     # whitespace tokens not yet known to be interior
        self.counts = {"cot": 0, "response": 0}
        self.n_pending = 0
        self.label, self.flush = None, None
        self.fed_ids, self.fed_labels = [], []
        self.token_buf = {l: [] for l in self.token_layers}
        self.armed = True

    def _is_ws(self, tok: int) -> bool:
        if tok not in self._ws_cache:
            self._ws_cache[tok] = self.tokenizer.decode([tok]).strip() == ""
        return self._ws_cache[tok]

    def _label_token(self, tok: int) -> tuple[str, str | None]:
        """ (label, flush) for one fed generated token. label in {cot, response, pending, skip};
            flush in {None, "commit", "drop"} says what to do with pending whitespace first. """
        if tok == self.think_start and self.segment == "pre":
            self.segment = "cot"
            return "skip", None
        if tok == self.think_end and self.segment in ("pre", "cot"):
            self.segment = "response"
            return "skip", "drop"                         # trailing CoT whitespace
        if tok in self.special:
            return "skip", None
        if self.segment == "pre":                         # no CoT this turn (thinking off / non-reasoning model)
            self.segment = "response"
        if self._is_ws(tok):
            # leading whitespace is dropped; interior whitespace waits for the next real token
            return ("pending", None) if self.counts[self.segment] > 0 else ("skip", None)
        return self.segment, "commit"

    @property
    def cot_closed(self) -> bool:
        """ False if the last generation ended inside the CoT. """
        return self.segment != "cot"

    # -- hooks ---------------------------------------------------------------

    def _embed_pre_hook(self, module, args):
        if not self.armed:
            return
        ids = args[0] if args else None
        if ids is None or ids.shape[0] != 1:
            raise RuntimeError("HiddenStateRecorder needs batch size 1 and input_ids (not inputs_embeds)")
        if self.phase == "prefill" and ids.shape[1] == self.prompt_len:
            self.label = "prefill"
            return
        if ids.shape[1] != 1:
            raise RuntimeError(f"Expected one token per decode step, got {ids.shape[1]} "
                               "(chunked prefill / assisted decoding aren't supported)")
        self.phase = "decode"
        tok = int(ids[0, 0])
        self.label, self.flush = self._label_token(tok)
        if self.flush == "commit" and self.n_pending:
            self.counts[self.label] += self.n_pending
        if self.flush in ("commit", "drop"):
            self.n_pending = 0
        if self.label in ("cot", "response"):
            self.counts[self.label] += 1
        elif self.label == "pending":
            self.n_pending += 1
        self.fed_ids.append(tok)
        self.fed_labels.append(self.label)

    def _layer_hook(self, idx: int, layer: int):
        def hook(module, inputs, output):
            if not self.armed or self.label is None:
                return
            h = output[0] if isinstance(output, tuple) else output       # [1, T, H]
            if self.label == "prefill":
                s, e = self.user_span
                x = h[0].float()
                self.prefill["user_last"][idx] = x[e - 1].to(self.store)
                self.prefill["user_mean"][idx] = x[s:e].mean(0).to(self.store)
                self.prefill["prompt_last"][idx] = x[-1].to(self.store)
                return
            x = h[0, -1].float().to(self.store)
            if self.flush == "commit":
                self.sums[self.label][idx] += self.pending[idx]
                self.pending[idx].zero_()
            elif self.flush == "drop":
                self.pending[idx].zero_()
            if self.label in ("cot", "response"):
                self.sums[self.label][idx] += x
            elif self.label == "pending":
                self.pending[idx] += x
            if layer in self.token_buf:
                self.token_buf[layer].append(h[0, -1].detach().to(self.store, torch.bfloat16))
        return hook

    def __enter__(self):
        self.handles.append(self.model.get_input_embeddings().register_forward_pre_hook(self._embed_pre_hook))
        for idx, l in enumerate(self.layers):
            self.handles.append(self.layer_modules[l].register_forward_hook(self._layer_hook(idx, l)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    # -- output --------------------------------------------------------------

    def result(self) -> dict:
        """ {span: [n_layers, H] bf16 CPU} for SPANS, plus counts and (optionally) per-token states.
            Empty spans (no CoT, empty response) are zeros; check cot_tokens/response_tokens. """
        out = {name: t.to(torch.bfloat16).cpu() for name, t in self.prefill.items()}
        for seg in ("cot", "response"):
            out[f"{seg}_mean"] = (self.sums[seg] / max(self.counts[seg], 1)).to(torch.bfloat16).cpu()
        out["cot_tokens"], out["response_tokens"] = self.counts["cot"], self.counts["response"]
        out["token_ids"] = list(self.fed_ids)        # generated tokens that were fed back (have states)
        out["token_labels"] = list(self.fed_labels)
        if self.token_layers:
            out["token_layers"] = list(self.token_layers)
            out["token_states"] = (torch.stack([torch.stack(self.token_buf[l]) for l in self.token_layers], 1).cpu()
                                   if self.fed_ids else torch.zeros(0, len(self.token_layers), self.H, dtype=torch.bfloat16))
        out["layers"] = list(self.layers)
        self.armed = False
        return out
