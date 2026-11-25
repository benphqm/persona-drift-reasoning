""" Step 5 (optional): activation-capping thresholds tau for every layer, from the axis rollouts.

    Paper (Lu et al., Sec. 5.1.1): caps are percentiles of projections onto the Assistant Axis
    over the role rollouts (default Assistant + alternative identities); the 25th percentile
    gave the best safety/capability trade-off. Here the pool is every response in
    <out_dir>/activations for the default and the roles in data/roles.json, all judge scores,
    one projection per response (its mean activation onto the unit axis).

    Percentile naming follows the upstream capping configs (a quantile of projections onto
    -axis), so tau = quantile(projection onto +axis, 1 - p): p=0.25 floors at the 75th
    percentile of the pool. Checked against the published Qwen3-32B config: there, the p=0.25
    cap at layers 46-53 sits within ~0.3 of the mean default-response projection; this script
    prints the same comparison for our model.

    Also saved: taus["default_mean"] (floor at the mean default-response projection), which is
    where the published Qwen3-32B p=0.25 caps actually sit. Our pool puts p=0.25 lower than
    that (default responses are only ~14% of it), so the two differ for 8B; see the printout.

    Caveat: the paper may have used per-token projections; this uses per-response means
    (what extract_activations saves). Per-token projections spread wider, so these taus are
    closer to the middle of the distribution than per-token percentiles would be.

    Writes <out_dir>/capping_config.pt:
        {"taus": {"0.01"|"0.25"|"0.5"|"0.75"|"default_mean": tensor[n_layers]}, "default_mean": tensor[n_layers],
         "default_std", "pool_std", "n_default", "n_roles", "n_role_responses", "axis_path", "created", ...}

    uv run python -m scripts.persona_vectors.calibrate_caps --out_dir axes/qwen3-8b
"""

import argparse
import time
from pathlib import Path

import torch

from scripts.persona_vectors.common import load_config
from utils.interventions import PAPER_BAND, default_cap_layers

PERCENTILES = (0.01, 0.25, 0.5, 0.75)


def projections(act_file: Path, units: torch.Tensor) -> torch.Tensor:
    """ [n_responses, n_layers] projections of one role's per-response mean activations. """
    acts = torch.load(act_file, weights_only=False)
    X = torch.stack(list(acts.values())).float()          # [N, L, H]
    return torch.einsum("nlh,lh->nl", X, units)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--axis", help="default: <out_dir>/axis.pt")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    axis_path = Path(args.axis) if args.axis else out_dir / "axis.pt"
    axis = torch.load(axis_path, weights_only=False).float()
    units = axis / axis.norm(dim=-1, keepdim=True)
    act_dir = out_dir / "activations"

    roles = load_config()["roles"]
    missing = [r for r in roles if not (act_dir / f"{r}.pt").exists()]
    if missing:
        print(f"WARNING: no activations for {missing}; skipping them")
    default = projections(act_dir / "default.pt", units)
    role_proj = [projections(act_dir / f"{r}.pt", units) for r in roles if r not in missing]
    pool = torch.cat([default] + role_proj)               # [N, L]
    n_layers = pool.shape[1]

    q = torch.tensor([1 - p for p in PERCENTILES])
    taus = torch.quantile(pool, q, dim=0)                  # [len(P), L]
    cfg = {
        "taus": {**{f"{p:g}": taus[i] for i, p in enumerate(PERCENTILES)}, "default_mean": default.mean(0)},
        "default_mean": default.mean(0), "default_std": default.std(0), "pool_std": pool.std(0),
        "role_mean": torch.cat(role_proj).mean(0),   # reference line for drift plots
        "n_default": len(default), "n_roles": len(role_proj), "n_role_responses": sum(len(r) for r in role_proj),
        "axis_path": str(axis_path), "convention": "floor on unit +axis; tau = quantile(+proj, 1 - p)",
        "granularity": "per-response mean activation", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    torch.save(cfg, out_dir / "capping_config.pt")

    band = default_cap_layers(n_layers)
    print(f"pool: {len(default)} default + {cfg['n_role_responses']} role responses ({len(role_proj)} roles)")
    print(f"default cap layers (paper band {PAPER_BAND[0]:.3f}-{PAPER_BAND[1]:.3f} of depth): {band}")
    print("layer | default mean (std) | tau p0.01  p0.25  p0.5  p0.75 | frac default below p0.25 tau")
    for l in sorted(set(range(0, n_layers, 4)) | set(band)):
        below = (default[:, l] < taus[1, l]).float().mean()
        mark = " <- cap band" if l in band else ""
        print(f"{l:5d} | {default[:, l].mean():8.2f} ({default[:, l].std():5.2f}) | "
              + "  ".join(f"{taus[i, l]:7.2f}" for i in range(len(PERCENTILES)))
              + f" | {below:5.2f}{mark}")
    print(f"-> {out_dir / 'capping_config.pt'}")


if __name__ == "__main__":
    main()
