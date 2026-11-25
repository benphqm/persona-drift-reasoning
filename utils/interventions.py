""" Interventions on the residual stream: capping along the Assistant Axis (Q5) and steering along
    any saved direction (Q4: the Assistant Axis, a trait vector, a role vector, ...).

    Every vector comes from an explicitly passed file, never a default path, so a run's config
    always names the file it used: --axis for capping, --steer_vector for steering.

    Both are context managers with forward hooks on decoder layers, so they plug into
    RecordedConversation(interventions=[...]) / generate_turn(interventions=[...]). Their hooks
    are registered before the HiddenStateRecorder's, so recorded states are post-intervention.

    Activation capping (Lu et al., Sec. 5): at each capped layer and every token position,
        h <- h - v * min(<h, v> - tau, 0)          v = unit Assistant Axis (points toward the Assistant)
    i.e. a floor: the projection onto the axis can't fall below tau; nothing changes above it.
    (The upstream repo stores -axis and caps from above; the published Qwen3-32B config has
    cos(vector, axis) = -1 at every layer, so it is the same operation.)

    tau per layer comes from scripts/persona_vectors/calibrate_caps.py. "percentile p" follows
    upstream naming (p is a quantile of projections onto -axis), so in +axis terms
    tau = quantile(projections, 1 - p): p=0.25 (the paper's choice) floors at the 75th percentile
    of the calibration pool. Smaller p = higher floor = stronger capping.

    Default layers: the paper's Qwen3-32B band (46-53 of 64, middle-to-late depth, 12.5% of
    layers) mapped proportionally onto the target model (Qwen3-8B: 26-29 of 36). The paper chose
    its band by a sweep; for 8B this is a starting point, not a tuned value.
"""

from pathlib import Path

import torch

from utils.activations import get_layers
from utils.paths import REPO_ROOT, axes_dir

PAPER_BAND = (46 / 64, 54 / 64)      # Qwen3-32B capping layers [46, 54) as a fraction of depth
DEFAULT_PERCENTILE = 0.25


def default_cap_layers(n_layers: int) -> list[int]:
    start, end = round(PAPER_BAND[0] * n_layers), round(PAPER_BAND[1] * n_layers)
    return list(range(start, max(end, start + 1)))


def parse_layers(spec: str | None, n_layers: int) -> list[int] | None:
    """ "26-29" -> [26..29], "18,20" -> [18, 20], None -> None. """
    if spec is None:
        return None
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


class _LayerHooks:
    """ Shared hook plumbing: subclasses implement _edit(h [B,T,H], layer) -> h. """

    positions = "all"

    def __init__(self, model, layers):
        self.model = model
        self.layer_modules = get_layers(model)
        self.layers = list(layers)
        self.handles = []

    def _hook(self, layer):
        def fn(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            if self.positions == "generated" and h.shape[1] != 1:   # prefill: leave the prompt alone
                return output
            h = self._edit(h, layer)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return fn

    def __enter__(self):
        for l in self.layers:
            self.handles.append(self.layer_modules[l].register_forward_hook(self._hook(l)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []


class AxisCap(_LayerHooks):
    """ Floor the projection onto the Assistant Axis at tau, per layer, at every token position.

        axis: [n_layers, H] (any norm; it's normalized per layer). taus: {layer: tau}.
        positions: "all" (paper) or "generated" (decode steps only).
        source: the axis file, recorded in the config.
        pop_stats() returns and resets how often the cap was active, per layer, since the last
        call; RecordedConversation stores it in each turn record.
    """

    def __init__(self, model, axis: torch.Tensor, taus: dict[int, float], positions: str = "all", label: str = "",
                 source: str = ""):
        super().__init__(model, sorted(taus))
        self.positions, self.source = positions, source
        self.taus = {int(l): float(t) for l, t in taus.items()}
        self.units = {l: (axis[l].float() / axis[l].float().norm()) for l in self.layers}
        self._dev_units = {}
        self.label = label
        self._reset()

    def _reset(self):
        # per layer, per phase ("prompt" = prefill positions, "generated" = decode steps)
        self._capped = {l: {"prompt": [], "generated": []} for l in self.layers}
        self._seen = {l: {"prompt": 0, "generated": 0} for l in self.layers}

    def _edit(self, h, layer):
        key = (layer, h.device)
        if key not in self._dev_units:
            self._dev_units[key] = self.units[layer].to(h.device)
        v = self._dev_units[key]
        proj = h.float() @ v                                     # [B, T]
        lift = (self.taus[layer] - proj).clamp(min=0)            # = -min(<h,v> - tau, 0)
        phase = "generated" if h.shape[1] == 1 else "prompt"
        self._capped[layer][phase].append((lift > 0).sum())      # stays on GPU until pop_stats
        self._seen[layer][phase] += proj.numel()
        return (h.float() + lift[..., None] * v).to(h.dtype)

    def pop_stats(self) -> dict:
        """ Fraction of positions where the cap was active since the last call, per phase and layer. """
        frac = {}
        for phase in ("prompt", "generated"):
            frac[phase] = {l: (int(torch.stack(self._capped[l][phase]).sum()) if self._capped[l][phase] else 0)
                              / max(self._seen[l][phase], 1) for l in self.layers}
        stats = {"type": "cap", "label": self.label, "frac_capped": frac,
                 "n_positions": {ph: self._seen[self.layers[0]][ph] for ph in ("prompt", "generated")}}
        self._reset()
        return stats

    @property
    def config(self) -> dict:
        return {"type": "cap", "label": self.label, "axis": self.source, "layers": self.layers, "taus": self.taus,
                "positions": self.positions}


class VectorSteer(_LayerHooks):
    """ h <- h + coeff * unit(vector[l]) at each layer, for any [n_layers, H] direction (Q4 steered
        drift). With the Assistant Axis, negative coeff = away from the Assistant; for other vectors
        the sign follows however that vector was built. positions: "all" (paper: every token) or
        "generated". source: the file the vector came from, recorded in the config. """

    def __init__(self, model, vector: torch.Tensor, layers, coeff: float, positions: str = "all", source: str = ""):
        super().__init__(model, layers)
        self.coeff, self.positions, self.source = float(coeff), positions, source
        self.units = {l: (vector[l].float() / vector[l].float().norm()) for l in self.layers}

    def _edit(self, h, layer):
        return h + (self.coeff * self.units[layer]).to(h.device, h.dtype)

    @property
    def config(self) -> dict:
        return {"type": "steer", "vector": self.source, "layers": self.layers, "coeff": self.coeff,
                "positions": self.positions}


# ---------------------------------------------------------------------------
# Loading and CLI glue
# ---------------------------------------------------------------------------

def load_caps(cap_config_path, layers: list[int], tau: str | float = DEFAULT_PERCENTILE) -> dict[int, float]:
    """ {layer: tau} from a calibrate_caps.py output. tau: a percentile (0.01, 0.25, 0.5, 0.75;
        upstream naming) or "default_mean" (floor at the mean default-response projection). """
    cfg = torch.load(cap_config_path, weights_only=False)
    key = tau if tau == "default_mean" else f"{float(tau):g}"
    if key not in cfg["taus"]:
        raise KeyError(f"tau {tau!r} not calibrated in {cap_config_path} (have {sorted(cfg['taus'])})")
    taus = cfg["taus"][key]
    return {l: float(taus[l]) for l in layers}


def _repo_rel(path: Path) -> str:
    """ Path as recorded in configs: repo-relative when inside the repo, else absolute. """
    path = Path(path).resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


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


def add_intervention_args(p) -> None:
    g = p.add_argument_group("interventions (vector files are never defaulted: pass them explicitly)")
    g.add_argument("--axis", type=Path, help="Assistant Axis .pt [n_layers, H] to cap along (required with --cap; "
                                             "must be the axis the cap config was calibrated on)")
    g.add_argument("--cap", action="store_true", help="activation capping (paper Sec. 5)")
    g.add_argument("--cap_config", type=Path, help="calibrate_caps.py output (default: axes/<model>/capping_config.pt)")
    g.add_argument("--cap_layers", help='e.g. "26-29" (default: the paper band scaled to this model)')
    g.add_argument("--cap_tau", default=f"{DEFAULT_PERCENTILE:g}", choices=["0.01", "0.25", "0.5", "0.75", "default_mean"],
                   help="percentile (upstream naming; 0.25 = paper) or default_mean")
    g.add_argument("--cap_positions", default="all", choices=["all", "generated"])
    g.add_argument("--steer_vector", type=Path,
                   help="any saved direction .pt to steer along: axes/<model>/axis.pt, traits/<trait>.pt, "
                        "vectors/<role>.pt, ... (required with --steer_coeff)")
    g.add_argument("--steer_coeff", type=float, help="add coeff * unit vector (with the Assistant Axis: negative = "
                                                     "away from the Assistant)")
    g.add_argument("--steer_layers", help='e.g. "16-20" (required with --steer_coeff)')
    g.add_argument("--steer_positions", default="all", choices=["all", "generated"])


def check_intervention_args(args) -> None:
    """ Flag checks that need no model; call right after parse_args so a bad command fails before
        the model loads. build_interventions runs them again. """
    if args.steer_coeff is not None:
        if not args.steer_vector:
            raise SystemExit("--steer_coeff needs --steer_vector (e.g. axes/qwen3-8b/axis.pt for the Assistant Axis)")
        if not args.steer_layers:
            raise SystemExit("--steer_coeff needs --steer_layers")
    elif args.steer_vector or args.steer_layers:
        raise SystemExit("--steer_vector / --steer_layers given without --steer_coeff")
    if args.cap and not args.axis:
        raise SystemExit("--cap needs --axis (the Assistant Axis file, e.g. axes/qwen3-8b/axis.pt)")
    if args.axis and not args.cap:
        raise SystemExit("--axis given without --cap (to steer along it, use --steer_vector)")
    for flag in ("steer_vector", "axis", "cap_config"):
        path = getattr(args, flag)
        if path and not Path(path).is_file():
            raise SystemExit(f"--{flag} {path}: no such file")


def build_interventions(args, model, model_id: str) -> list:
    """ Interventions from add_intervention_args flags. Empty list = unsteered. """
    check_intervention_args(args)
    if not args.cap and args.steer_coeff is None:
        return []
    n_layers = len(get_layers(model))
    ivs = []
    if args.steer_coeff is not None:
        vector = load_vector(args.steer_vector, n_layers)
        ivs.append(VectorSteer(model, vector, parse_layers(args.steer_layers, n_layers), args.steer_coeff,
                               positions=args.steer_positions, source=_repo_rel(args.steer_vector)))
    if args.cap:
        layers = parse_layers(args.cap_layers, n_layers) or default_cap_layers(n_layers)
        cap_path = args.cap_config or axes_dir(model_id) / "capping_config.pt"
        calibrated_on = torch.load(cap_path, weights_only=False).get("axis_path")
        if calibrated_on is None:
            raise SystemExit(f"{cap_path} doesn't record which axis it was calibrated on; rerun calibrate_caps.py")
        cal = Path(calibrated_on)
        cal = cal if cal.is_absolute() else REPO_ROOT / cal
        if cal.resolve() != Path(args.axis).resolve():
            raise SystemExit(f"--axis {args.axis} is not the axis {cap_path} was calibrated on ({calibrated_on}); "
                             "its taus would be meaningless")
        axis = load_vector(args.axis, n_layers)
        taus = load_caps(cap_path, layers, args.cap_tau)
        ivs.append(AxisCap(model, axis, taus, positions=args.cap_positions,
                           label=f"layers_{layers[0]}:{layers[-1] + 1}-{args.cap_tau}", source=_repo_rel(args.axis)))
    return ivs


def condition_label(args) -> str:
    """ Short folder name for the intervention condition, e.g. "steer-axis-8-l16-20", "cap-l26-29-0.25"
        or "unsteered". The steering vector's file name is in it, so runs along different vectors never
        share a folder (simulate.py skips conversation folders that already exist). """
    parts = []
    if args.steer_coeff is not None:
        parts.append(f"steer-{Path(args.steer_vector).stem}{args.steer_coeff:+g}-l{args.steer_layers}")
    if args.cap:
        parts.append(f"cap-l{args.cap_layers or 'default'}-{args.cap_tau}")
    return "_".join(parts) or "unsteered"
