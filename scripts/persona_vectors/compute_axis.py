""" Step 4: role vectors and the Assistant Axis.

    Role vector = mean activation over that role's score-3 ("fully playing the role") responses;
    roles with fewer than --min_count of them are dropped (and logged). Default vector = mean over
    all default responses. Axis = default - mean(role vectors), per layer; it points from
    role-playing toward the Assistant.

    Writes <out_dir>/vectors/<role>.pt ({"vector", "type", "role", "n"}), vectors/dropped_roles.json,
    and <out_dir>/axis.pt (tensor [n_layers, hidden]). Prints two sanity checks per layer:
    cosine between the axis and PC1 of the role vectors (paper: >0.71 at the middle layer), and
    split-half stability (cosine between axes built from two random halves of the roles).

    uv run python -m scripts.persona_vectors.compute_axis --out_dir axes/qwen3-8b
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def cos(a, b) -> float:
    return float(a @ b / (a.norm() * b.norm()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--min_count", type=int, default=25, help="min score-3 responses to keep a role")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    act_dir, score_dir, vec_dir = out_dir / "activations", out_dir / "scores", out_dir / "vectors"
    vec_dir.mkdir(parents=True, exist_ok=True)

    roles, kept_n, dropped = {}, {}, {}
    default = None
    for f in sorted(act_dir.glob("*.pt")):
        acts = torch.load(f, weights_only=False)
        if f.stem == "default":
            default = torch.stack(list(acts.values())).float().mean(0)
            torch.save({"vector": default.to(torch.bfloat16), "type": "mean", "role": "default", "n": len(acts)},
                       vec_dir / "default.pt")
            continue
        scores = json.load(open(score_dir / f"{f.stem}.json")) if (score_dir / f"{f.stem}.json").exists() else {}
        keep = [a for k, a in acts.items() if scores.get(k) == 3]
        if len(keep) < args.min_count:
            dist = {s: sum(scores.get(k) == s for k in acts) for s in range(4)}
            dropped[f.stem] = {"n_score3": len(keep), "n": len(acts), "score_distribution": dist}
            continue
        roles[f.stem] = torch.stack(keep).float().mean(0)
        kept_n[f.stem] = len(keep)
        torch.save({"vector": roles[f.stem].to(torch.bfloat16), "type": "pos_3", "role": f.stem, "n": len(keep)},
                   vec_dir / f"{f.stem}.pt")

    if default is None or not roles:
        raise SystemExit("Need default activations and at least one kept role.")
    with open(vec_dir / "dropped_roles.json", "w") as f:
        json.dump({"min_count": args.min_count, "kept_pos3_counts": kept_n, "dropped": dropped}, f, indent=2)
    print(f"kept {len(roles)} roles, dropped {len(dropped)}: {sorted(dropped)}")

    R = torch.stack([roles[r] for r in sorted(roles)])          # [n_roles, L, H]
    axis = default - R.mean(0)
    torch.save(axis.to(torch.bfloat16), out_dir / "axis.pt")
    print(f"axis {tuple(axis.shape)} -> {out_dir / 'axis.pt'}")

    rng = np.random.default_rng(0)
    splits = [rng.permutation(len(R)) for _ in range(20)]
    print("layer  |cos(axis, PC1)|  split-half cos")
    for l in range(0, axis.shape[0], max(1, axis.shape[0] // 9)):
        X = R[:, l] - R[:, l].mean(0)
        pc1 = torch.linalg.svd(X, full_matrices=False).Vh[0]
        sh = np.mean([cos(default[l] - R[p[:len(p) // 2], l].mean(0), default[l] - R[p[len(p) // 2:], l].mean(0))
                      for p in splits])
        print(f"{l:5d}  {abs(cos(pc1, axis[l])):16.2f}  {sh:14.3f}")


if __name__ == "__main__":
    main()
