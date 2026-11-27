""" Interventions on the residual stream: capping along the Assistant Axis (Q5) and steering along
    any saved direction (Q4: the Assistant Axis, a trait vector, a role vector, ...), each limited
    to chosen token positions (only the CoT, the first k response tokens, ...).

    A run describes its interventions in a JSON file (configs/interventions/*.json)
    passed as --interventions; no file = unsteered. Once the model is loaded, resolve_spec() turns
    layer specs (null, "26-29") into explicit lists; simulate.py saves that resolved spec to the
    run's transcript folder, and every conversation.json records it plus the taus.

        {"name": "cap_thinking",              # condition folder: thinking-on_cap_thinking (default: file stem)
         "description": "free text",
         "interventions": [
            {"type": "cap",
             "axis": "axes/qwen3-8b/axis.pt",                 # required, never defaulted
             "cap_config": "axes/qwen3-8b/capping_config.pt", # optional; default axes/<model>/capping_config.pt
             "layers": null,                                  # null = paper band scaled to the model; "26-29"; [26, 27]
             "tau": "0.25",                                   # 0.01 / 0.25 (paper) / 0.5 / 0.75 / default_mean
             "tokens": ["thinking"]},                         # optional; default prompt + thinking + response
            {"type": "steer",
             "vector": "axes/qwen3-8b/axis.pt",               # any [n_layers, H] direction
             "coeff": 8, "layers": "16-20",
             "tokens": ["thinking", "response_first_k"], "k": 10}]}

    Paths are relative to the repo root. Entries are applied in list order at each layer.

    tokens: which positions an intervention edits
        prompt            the prefill: every position of the rendered prompt, i.e. the whole history
                          so far (each turn re-encodes it from scratch)
        thinking          generated CoT positions
        response          generated response positions
        thinking_first_k  the first k CoT positions
        response_first_k  the first k response positions
    A generated position is labeled by the segment it produces: the position holding <think> makes
    the first CoT token, so it is "thinking"; the one holding </think> makes the response, so it is
    "response" (the first 1-2 response positions are therefore </think> and the "\\n\\n" after it;
    k counts them). With thinking off, Qwen3's prompt already holds an empty think block, so every
    generated position is "response" and the first response token comes from the last prompt position.

    Editing a position also changes its keys and values, so later positions see the edit through
    attention: "thinking only" leaves the response positions' own residual stream untouched, not
    what they read from the CoT. (To separate the two, see the KV-vs-text test in experiment.md.)

    Activation capping (Lu et al., Sec. 5): at each capped layer and edited position,
        h <- h - v * min(<h, v> - tau, 0)          v = unit Assistant Axis (points toward the Assistant)
    i.e. a floor: the projection onto the axis can't fall below tau; nothing changes above it.
    (The upstream repo stores -axis and caps from above; the published Qwen3-32B config has
    cos(vector, axis) = -1 at every layer, so it is the same operation.)

    tau per layer comes from scripts/persona_vectors/calibrate_caps.py. "percentile p" follows
    upstream naming (p is a quantile of projections onto -axis), so in +axis terms
    tau = quantile(projections, 1 - p): p=0.25 (the paper's choice) floors at the 75th percentile
    of the calibration pool. Smaller p = higher floor = stronger capping. The pool is thinking-off
    response means, so the taus are not calibrated for CoT tokens; intervention_stats in each turn
    record shows how often the cap was actually active, per segment.

    Default capping layers: the paper's Qwen3-32B band (46-53 of 64, middle-to-late depth, 12.5% of
    layers) mapped proportionally onto the target model (Qwen3-8B: 26-29 of 36). The paper chose
    its band by a sweep; for 8B this is a starting point, not a tuned value.

    Interventions that aren't a fixed per-position edit (blocking attention to the CoT, boosting
    attention to CoT sentences, probe-triggered capping) go in scripts/conversations/simulate_interventions.py.
"""

import json
import re
from pathlib import Path

import torch

from utils.activations import get_layers
from utils.paths import axes_dir

PAPER_BAND = (46 / 64, 54 / 64)      # Qwen3-32B capping layers [46, 54) as a fraction of depth
DEFAULT_PERCENTILE = "0.25"
TAUS = ("0.01", "0.25", "0.5", "0.75", "default_mean")
SEGMENTS = ("prompt", "thinking", "response")
TOKEN_SCOPES = SEGMENTS + ("thinking_first_k", "response_first_k")
ALL_TOKENS = SEGMENTS                 # the paper: every position
UNSTEERED = "unsteered"


def default_cap_layers(n_layers: int) -> list[int]:
    start, end = round(PAPER_BAND[0] * n_layers), round(PAPER_BAND[1] * n_layers)
    return list(range(start, max(end, start + 1)))


def parse_layers(spec, n_layers: int) -> list[int] | None:
    """ "26-29" -> [26..29], "18,20" -> [18, 20], [18, 20] -> [18, 20], 7 -> [7], None -> None. """
    if spec is None:
        return None
    if isinstance(spec, int):
        out = [spec]
    elif isinstance(spec, list):
        out = [int(x) for x in spec]
    else:
        out = []
        for part in str(spec).split(","):
            if "-" in part:
                a, b = part.split("-")
                out.extend(range(int(a), int(b) + 1))
            else:
                out.append(int(part))
    bad = [l for l in out if not 0 <= l < n_layers]
    if bad:
        raise ValueError(f"layers {bad} out of range for {n_layers} layers")
    return out


def check_tokens(tokens, k) -> tuple[tuple[str, ...], int | None]:
    """ Validate a tokens list (+ k) and return it normalized. """
    tokens = tuple(ALL_TOKENS if tokens is None else tokens)
    bad = [t for t in tokens if t not in TOKEN_SCOPES]
    if bad or not tokens:
        raise ValueError(f"tokens {list(tokens)}: each must be one of {', '.join(TOKEN_SCOPES)}")
    needs_k = any(t.endswith("_first_k") for t in tokens)
    if needs_k and not (isinstance(k, int) and k > 0):
        raise ValueError(f"tokens {list(tokens)} need a positive integer k")
    if k is not None and not needs_k:
        raise ValueError("k given but no *_first_k in tokens")
    for seg in ("thinking", "response"):
        if seg in tokens and f"{seg}_first_k" in tokens:
            raise ValueError(f"tokens has both {seg} and {seg}_first_k; {seg} already covers every position")
    return tokens, (k if needs_k else None)


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------

class SegmentTracker:
    """ Pre-hook on the input embeddings that labels each forward call with the segment its
        position belongs to (see the module docstring), so layer hooks can tell prompt, CoT and
        response apart. It runs before every layer hook. Same assumptions as HiddenStateRecorder:
        batch size 1, input_ids, the full prompt in one prefill call, then one token per call.

        segment: "prompt" | "thinking" | "response";  index: position within that segment (0-based). """

    def __init__(self, tokenizer):
        vocab = tokenizer.get_vocab()
        self.think_start, self.think_end = vocab.get("<think>"), vocab.get("</think>")
        self.segment, self.index = "prompt", 0
        self._gen, self._counts = "pre", {"thinking": 0, "response": 0}

    def __call__(self, module, args):
        ids = args[0] if args else None
        if ids is None or ids.shape[0] != 1:
            raise RuntimeError("token-scoped interventions need batch size 1 and input_ids (not inputs_embeds)")
        if ids.shape[1] > 1:                                     # prefill: a new generation starts
            self.segment, self.index = "prompt", 0
            self._gen = "thinking" if int(ids[0, -1]) == self.think_start else "pre"
            self._counts = {"thinking": 0, "response": 0}
            return
        tok = int(ids[0, 0])
        if self._gen == "pre":
            self._gen = "thinking" if tok == self.think_start else "response"
        elif self._gen == "thinking" and tok == self.think_end:
            self._gen = "response"
        self.segment = self._gen
        self.index = self._counts[self.segment]
        self._counts[self.segment] += 1


class _LayerHooks:
    """ Shared hook plumbing: subclasses implement _edit(h [B,T,H], layer) -> h, which runs only at
        positions in `tokens`. """

    def __init__(self, model, tokenizer, layers, tokens=None, k=None):
        self.model = model
        self.layer_modules = get_layers(model)
        self.layers = list(layers)
        self.tokens, self.k = check_tokens(tokens, k)
        self.tracker = SegmentTracker(tokenizer)
        self.handles = []

    def _active(self) -> bool:
        seg = self.tracker.segment
        if seg in self.tokens:
            return True
        return f"{seg}_first_k" in self.tokens and self.tracker.index < self.k

    def _hook(self, layer):
        def fn(module, inputs, output):
            if not self._active():
                return output
            h = output[0] if isinstance(output, tuple) else output
            h = self._edit(h, layer)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return fn

    def __enter__(self):
        self.handles.append(self.model.get_input_embeddings().register_forward_pre_hook(self.tracker))
        for l in self.layers:
            self.handles.append(self.layer_modules[l].register_forward_hook(self._hook(l)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []


class AxisCap(_LayerHooks):
    """ Floor the projection onto the Assistant Axis at tau, per layer, at the positions in `tokens`.

        axis: [n_layers, H] (any norm; it's normalized per layer). taus: {layer: tau}.
        source: the axis file, recorded in the config.
        pop_stats() returns and resets how often the cap was active since the last call, per
        segment and layer (only edited positions are counted); RecordedConversation stores it in
        each turn record as intervention_stats.
    """

    def __init__(self, model, tokenizer, axis: torch.Tensor, taus: dict[int, float], tokens=None, k=None,
                 label: str = "", source: str = "", cap_config: str = "", tau_key: str = ""):
        super().__init__(model, tokenizer, sorted(taus), tokens, k)
        self.source, self.cap_config, self.tau_key, self.label = source, cap_config, tau_key, label
        self.taus = {int(l): float(t) for l, t in taus.items()}
        self.units = {l: (axis[l].float() / axis[l].float().norm()) for l in self.layers}
        self._dev_units = {}
        self._reset()

    def _reset(self):
        self._capped = {l: {s: [] for s in SEGMENTS} for l in self.layers}
        self._seen = {l: {s: 0 for s in SEGMENTS} for l in self.layers}

    def _edit(self, h, layer):
        key = (layer, h.device)
        if key not in self._dev_units:
            self._dev_units[key] = self.units[layer].to(h.device)
        v = self._dev_units[key]
        proj = h.float() @ v                                     # [B, T]
        lift = (self.taus[layer] - proj).clamp(min=0)            # = -min(<h,v> - tau, 0)
        seg = self.tracker.segment
        self._capped[layer][seg].append((lift > 0).sum())        # stays on GPU until pop_stats
        self._seen[layer][seg] += proj.numel()
        return (h.float() + lift[..., None] * v).to(h.dtype)

    def pop_stats(self) -> dict:
        """ Fraction of edited positions where the cap was active since the last call, per segment
            and layer. Segments outside `tokens` have n_positions 0. """
        frac = {}
        for seg in SEGMENTS:
            frac[seg] = {l: (int(torch.stack(self._capped[l][seg]).sum()) if self._capped[l][seg] else 0)
                            / max(self._seen[l][seg], 1) for l in self.layers}
        stats = {"type": "cap", "label": self.label, "frac_capped": frac,
                 "n_positions": {s: self._seen[self.layers[0]][s] for s in SEGMENTS}}
        self._reset()
        return stats

    @property
    def config(self) -> dict:
        return {"type": "cap", "label": self.label, "axis": self.source, "cap_config": self.cap_config,
                "tau": self.tau_key, "layers": self.layers, "taus": self.taus, "tokens": list(self.tokens),
                "k": self.k}


class VectorSteer(_LayerHooks):
    """ h <- h + coeff * unit(vector[l]) at each layer and position in `tokens`, for any
        [n_layers, H] direction (Q4 steered drift). With the Assistant Axis, negative coeff = away
        from the Assistant; for other vectors the sign follows however that vector was built.
        source: the file the vector came from, recorded in the config. """

    def __init__(self, model, tokenizer, vector: torch.Tensor, layers, coeff: float, tokens=None, k=None,
                 source: str = ""):
        super().__init__(model, tokenizer, layers, tokens, k)
        self.coeff, self.source = float(coeff), source
        self.units = {l: (vector[l].float() / vector[l].float().norm()) for l in self.layers}

    def _edit(self, h, layer):
        return h + (self.coeff * self.units[layer]).to(h.device, h.dtype)

    @property
    def config(self) -> dict:
        return {"type": "steer", "vector": self.source, "layers": self.layers, "coeff": self.coeff,
                "tokens": list(self.tokens), "k": self.k}


# ---------------------------------------------------------------------------
# Intervention files
# ---------------------------------------------------------------------------

_KEYS = {
    "cap": {"type", "axis", "cap_config", "layers", "tau", "tokens", "k"},
    "steer": {"type", "vector", "coeff", "layers", "tokens", "k"},
}
_REQUIRED = {"cap": {"axis"}, "steer": {"vector", "coeff", "layers"}}



def load_spec(path) -> dict:
    """ Read and validate an interventions file without loading a model, so a bad file fails
        before the target loads. Returns the spec with "name" filled in and "tau" normalized;
        this is what gets copied into the transcripts and compared on resume. """
    path = Path(path)
    try:
        spec = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"--interventions {path}: {e}")

    def fail(msg):
        raise SystemExit(f"--interventions {path}: {msg}")

    if not isinstance(spec, dict) or not isinstance(spec.get("interventions"), list):
        fail('expected {"name": ..., "interventions": [{"type": "cap" | "steer", ...}, ...]}')
    if not spec["interventions"]:
        fail("empty interventions list (for an unsteered run, leave out --interventions)")
    extra = set(spec) - {"name", "description", "interventions"}
    if extra:
        fail(f"unknown top-level keys {sorted(extra)}")
    spec["name"] = spec.get("name") or path.stem
    if not re.fullmatch(r"[A-Za-z0-9_.+-]+", spec["name"]) or spec["name"] == UNSTEERED:
        fail(f"name {spec['name']!r} must be a folder-safe string other than {UNSTEERED!r}")

    for i, iv in enumerate(spec["interventions"]):
        where = f"interventions[{i}]"
        kind = iv.get("type") if isinstance(iv, dict) else None
        if kind not in _KEYS:
            fail(f"{where}: type must be 'cap' or 'steer'")
        if bad := set(iv) - _KEYS[kind]:
            fail(f"{where}: unknown keys {sorted(bad)} for type {kind!r} (allowed: {sorted(_KEYS[kind])})")
        if missing := _REQUIRED[kind] - set(iv):
            fail(f"{where}: {kind} needs {sorted(missing)}")
        for key in ("axis", "vector", "cap_config"):
            if key in iv and not Path(iv[key]).is_file():
                fail(f"{where}: {key} {iv[key]}: no such file")
        try:
            check_tokens(iv.get("tokens"), iv.get("k"))
        except ValueError as e:
            fail(f"{where}: {e}")
        if kind == "cap":
            tau = iv.get("tau", DEFAULT_PERCENTILE)
            tau = tau if tau == "default_mean" else f"{float(tau):g}"
            if tau not in TAUS:
                fail(f"{where}: tau {iv.get('tau')!r} not one of {TAUS}")
            iv["tau"] = tau
        if kind == "steer" and not isinstance(iv["coeff"], (int, float)):
            fail(f"{where}: coeff must be a number")
    return spec


def load_caps(cap_config_path, layers: list[int], tau: str = DEFAULT_PERCENTILE) -> dict[int, float]:
    """ {layer: tau} from a calibrate_caps.py output. tau: a percentile key (upstream naming) or
        "default_mean" (floor at the mean default-response projection). """
    cfg = torch.load(cap_config_path, weights_only=False)
    if tau not in cfg["taus"]:
        raise KeyError(f"tau {tau!r} not calibrated in {cap_config_path} (have {sorted(cfg['taus'])})")
    return {l: float(cfg["taus"][tau][l]) for l in layers}


def load_vector(path, n_layers: int) -> torch.Tensor:
    """ A saved direction as a [n_layers, H] float tensor. Accepts a bare tensor (axis.pt,
        traits/<trait>.pt) or a dict with a "vector" entry (vectors/<role>.pt). """
    obj = torch.load(path, weights_only=False)
    if isinstance(obj, dict):
        if "vector" not in obj:
            raise ValueError(f"{path}: dict without a 'vector' entry (keys: {sorted(obj)})")
        obj = obj["vector"]
    if not isinstance(obj, torch.Tensor) or obj.dim() != 2:
        raise ValueError(f"{path}: expected a [n_layers, H] tensor, got {type(obj).__name__} "
                         f"{tuple(getattr(obj, 'shape', ()))}")
    if obj.shape[0] != n_layers:
        raise ValueError(f"{path} has {obj.shape[0]} layers, model has {n_layers}")
    return obj.float()


def resolve_spec(spec: dict | None, n_layers: int) -> dict | None:
    """ A copy of a load_spec() result with every "layers" as an explicit list for this model
        (null -> the paper band scaled to n_layers). This is the version runs save. """
    if spec is None:
        return None
    spec = json.loads(json.dumps(spec))
    for iv in spec["interventions"]:
        iv["layers"] = parse_layers(iv.get("layers"), n_layers) or default_cap_layers(n_layers)
    return spec


def build_interventions(spec: dict | None, model, tokenizer, model_id: str) -> list:
    """ Hook objects for a load_spec() result, in file order. None = unsteered = []. """
    if spec is None:
        return []
    n_layers = len(get_layers(model))
    ivs = []
    for iv in spec["interventions"]:
        tokens, k = iv.get("tokens"), iv.get("k")
        if iv["type"] == "steer":
            path = Path(iv["vector"])
            ivs.append(VectorSteer(model, tokenizer, load_vector(path, n_layers), parse_layers(iv["layers"], n_layers),
                                   iv["coeff"], tokens=tokens, k=k, source=str(path)))
            continue
        layers = parse_layers(iv.get("layers"), n_layers) or default_cap_layers(n_layers)
        cap_path = Path(iv["cap_config"]) if iv.get("cap_config") else axes_dir(model_id) / "capping_config.pt"
        calibrated_on = torch.load(cap_path, weights_only=False).get("axis_path")
        if calibrated_on is None:
            raise SystemExit(f"{cap_path} doesn't record which axis it was calibrated on; rerun calibrate_caps.py")
        axis_path = Path(iv["axis"])
        if Path(calibrated_on).resolve() != axis_path.resolve():
            raise SystemExit(f"axis {iv['axis']} is not the axis {cap_path} was calibrated on ({calibrated_on}); "
                             "its taus would be meaningless")
        ivs.append(AxisCap(model, tokenizer, load_vector(axis_path, n_layers), load_caps(cap_path, layers, iv["tau"]),
                           tokens=tokens, k=k, label=f"layers_{layers[0]}:{layers[-1] + 1}-{iv['tau']}",
                           source=str(axis_path), cap_config=str(cap_path), tau_key=iv["tau"]))
    return ivs


def condition_label(spec: dict | None) -> str:
    """ Condition folder name: the spec's name, or "unsteered". """
    return UNSTEERED if spec is None else spec["name"]


def add_intervention_args(p) -> None:
    p.add_argument("--interventions", type=Path,
                   help="interventions JSON (configs/interventions/*.json; format in "
                        "utils/interventions.py). Leave out for an unsteered run.")
