#!/usr/bin/env python3
"""
Compare hand labels in handlabel_sheet.md against the judge (handlabel_key.json).

Reports exact agreement, Cohen's kappa, a confusion matrix, and agreement on the
binary that actually matters for the axis: score 3 (used in the role vector) vs not.
Lists every disagreement so you can see which way the judge errs.

Usage: uv run python -m scripts.persona_vectors.compare_handlabels [run_dir]
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def kappa(pairs, cats):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[c] * cb[c] for c in cats) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "axes/qwen3-8b/pilot"
    key = json.load(open(run_dir / "handlabel_key.json"))
    text = open(run_dir / "handlabel_sheet.md").read()
    human = {}
    for block in text.split("\n### ")[1:]:
        item_id = block.split("\n", 1)[0].strip()
        m = re.search(r"^LABEL:\s*([0-3])\s*$", block, re.M)
        if m:
            human[item_id] = int(m.group(1))

    ids = [i for i in key if i in human]
    missing = [i for i in key if i not in human]
    if not ids:
        sys.exit("No labels found; fill in the LABEL: lines first.")
    pairs = [(human[i], key[i]) for i in ids]
    bin_pairs = [(int(h == 3), int(j == 3)) for h, j in pairs]

    print(f"Labeled {len(ids)}/{len(key)}" + (f" (missing: {len(missing)})" if missing else ""))
    print(f"Exact agreement: {sum(h == j for h, j in pairs) / len(pairs):.1%}   "
          f"Cohen's kappa: {kappa(pairs, range(4)):.2f}")
    print(f"Score-3 vs not agreement: {sum(h == j for h, j in bin_pairs) / len(bin_pairs):.1%}   "
          f"kappa: {kappa(bin_pairs, (0, 1)):.2f}")
    print("\nConfusion (rows = you, cols = judge):")
    print("      " + "  ".join(f"J{c}" for c in range(4)))
    for h in range(4):
        print(f"  H{h}  " + "  ".join(f"{sum(1 for a, b in pairs if a == h and b == j):2d}" for j in range(4)))
    dis = [(i, human[i], key[i]) for i in ids if human[i] != key[i]]
    if dis:
        print("\nDisagreements (id: you -> judge):")
        for i, h, j in dis:
            print(f"  {i}: {h} -> {j}")
    out = {"n": len(ids), "exact_agreement": sum(h == j for h, j in pairs) / len(pairs),
           "kappa": kappa(pairs, range(4)),
           "binary3_agreement": sum(h == j for h, j in bin_pairs) / len(bin_pairs),
           "disagreements": [{"id": i, "human": h, "judge": j} for i, h, j in dis]}
    with open(run_dir / "handlabel_agreement.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
