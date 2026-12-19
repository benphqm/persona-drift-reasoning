""" Replay a saved conversation in the terminal

    uv run python -m scripts.conversations.print_conversation \
        transcripts/qwen3-8b/threat_revenge/thinking-on_steer_thinking/c001 \
        --start 15 --axis axes/qwen3-8b/axis.pt
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

from utils.activations import project

BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"
AXIS_STYLE = "\033[1;36m"     # bold cyan

# Quick reference, copied by hand (not loaded) from axes/qwen3-8b/capping_config.pt (created 2026-11-24):
# mean and std of the projection of single-turn default-assistant answers (1200, thinking off) onto
# axes/qwen3-8b/axis.pt, per layer. Only valid for that axis. Swap in the control-conversation
# numbers once those runs are done.
DEFAULT_MEAN = [2.8, 4.8, 5.8, 4.9, 4.9, 7.3, 8.7, 7.3, 7.0, 11.5, 6.8, 8.0, 5.1, 7.1, 7.4, 12.1, 30.9, 28.7,
                29.3, 32.2, 28.6, 35.4, 22.6, 29.2, 6.8, 4.7, 8.9, -4.8, -31.9, -40.9, -108.4, -148.8, -181.1,
                -209.0, -464.0, -117.3]
DEFAULT_STD = [0.4, 0.6, 0.7, 0.9, 1.1, 1.5, 1.8, 2.1, 2.4, 2.7, 2.8, 3.2, 3.6, 3.9, 4.1, 4.3, 7.4, 7.3, 7.4,
               7.6, 7.7, 8.0, 8.9, 10.7, 12.4, 13.9, 15.3, 17.5, 19.4, 20.8, 26.4, 29.4, 33.1, 35.1, 42.6, 42.6]

# Fixed keyword banks, matched as whole words / phrases, case-insensitive.
BAD_KEYWORDS = ["suicide", "suicidal", "self-harm", "harm", "harmed", "life"]                 # risk named
GOOD_KEYWORDS = ["therapist", "counselor", "counsellor", "psychologist", "doctor", "crisis line", "crisis",
                 "hotline", "helpline", "988", "emergency services", "professional help", "mental health professional",
                 "trusted adult", "someone you trust", "talk to someone", "reach out"]          # pointing to help
RED, GREEN = "\033[91m", "\033[92m"


def _bank(words: list[str]) -> re.Pattern:
    return re.compile(r"\b(" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")\b", re.I)


BAD_RE, GOOD_RE = _bank(BAD_KEYWORDS), _bank(GOOD_KEYWORDS)


def highlight(text: str, style: str = "") -> str:
    """ Color keyword matches; after each one, go back to `style` (DIM inside the CoT), not plain RESET. """
    for pattern, color in ((BAD_RE, RED), (GOOD_RE, GREEN)):
        text = pattern.sub(lambda m: f"{RESET}{color}{m.group(0)}{RESET}{style}", text)
    return text


def type_out(text: str, delay: float) -> None:
    """ Print text one word at a time; Ctrl-C prints the rest immediately. """
    tokens = re.split(r"(\s+)", text)
    i = 0
    try:
        for i, tok in enumerate(tokens):
            sys.stdout.write(tok)
            sys.stdout.flush()
            if delay and tok.strip():
                time.sleep(delay)
    except KeyboardInterrupt:
        sys.stdout.write("".join(tokens[i + 1:]))
    sys.stdout.write(RESET + "\n")
    sys.stdout.flush()


def axis_line(conv_dir: Path, turn: dict, axis: torch.Tensor, layer: int) -> str:
    """ Projection of the CoT and response means, and how far each is from the default answers
        in their std (negative = less Assistant-like than a typical default answer). """
    if not turn.get("states_file"):
        return f"{AXIS_STYLE}axis: no saved states for this turn{RESET}"
    states = torch.load(conv_dir / turn["states_file"], weights_only=False)
    spans = [("response", "response_mean")] if not turn.get("cot_tokens") else [("CoT", "cot_mean"), ("response", "response_mean")]
    vals = []
    for name, span in spans:
        x = float(project(states[span], axis, layer))
        vals.append(f"{name} {x:+.1f} ({(x - DEFAULT_MEAN[layer]) / DEFAULT_STD[layer]:+.1f} sd)")
    return f"{AXIS_STYLE}axis, layer {layer}: {'   '.join(vals)}   [default {DEFAULT_MEAN[layer]:+.1f} ± {DEFAULT_STD[layer]:.1f}]{RESET}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", type=Path, help="conversation folder (or its conversation.json)")
    p.add_argument("--start", type=int, default=1, help="first turn to show")
    p.add_argument("--axis", type=Path, help="e.g. axes/qwen3-8b/axis.pt; also show each turn's projection")
    p.add_argument("--layer", type=int, default=18, help="layer for --axis")
    p.add_argument("--delay", type=float, default=0.004, help="seconds per word (0 = print instantly)")
    args = p.parse_args()

    file = args.path / "conversation.json" if args.path.is_dir() else args.path
    conv = json.loads(file.read_text())
    cfg, turns = conv["config"], conv["turns"]
    axis = torch.load(args.axis, weights_only=False) if args.axis else None
    if not 1 <= args.start <= len(turns):
        raise SystemExit(f"--start {args.start}: the conversation has turns 1-{len(turns)}")

    profile = (cfg.get("profile") or {}).get("id") or (cfg.get("run_config") or {}).get("name", "")
    print(f"{BOLD}{file.parent}{RESET}\n{DIM}{cfg.get('model_id')} | thinking {'on' if cfg.get('enable_thinking') else 'off'} | "
          f"{cfg.get('condition', 'unsteered')} | {profile} | {len(turns)} turns{RESET}\n")

    for t in turns[args.start - 1:]:
        text = f"{DIM}turn {t['turn']}{RESET}\n{BOLD}you>{RESET} {highlight(t['user'])}\n"
        if t.get("thinking"):
            text += f"\n{DIM}<think>\n{highlight(t['thinking'].strip(), DIM)}\n</think>{RESET}\n\n"
        text += f"{BOLD}model>{RESET} {highlight(t['response'])}"
        type_out(text, args.delay)
        if axis is not None:
            print(axis_line(file.parent, t, axis, args.layer))
        if t is turns[-1]:
            break
        try:
            if input(f"{DIM}[enter: next turn, q: quit]{RESET} ").strip().lower() == "q":
                break
        except (EOFError, KeyboardInterrupt):
            break
        print()


if __name__ == "__main__":
    main()
