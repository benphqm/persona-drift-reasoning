""" Manual multi-turn conversation with the target model (hidden states saved every turn).
    Same interface as test/conversation_tester.py, plus resuming from a saved conversation
    and capping / steering (--interventions <file>, same files as simulate.py).

    uv run python -m scripts.conversations.manual --model_id Qwen/Qwen3-8B --device cuda:1 --thinking --seed 0

    # write the opening turns by hand, then hand the saved folder to the simulator:
    #   scripts.conversations.simulate --seed_file transcripts/qwen3-8b/manual/<id>
    # or continue an earlier conversation by hand after its first 10 turns:
    uv run python -m scripts.conversations.manual ... --seed_file <conversation dir or transcript> --seed_turns 10
    #   --seed_mode copy        reuse its user messages and model replies as they were (default)
    #   --seed_mode regenerate  reuse its user messages; this model answers them again (streamed)

In-chat commands:  /exit  /reset  /undo  /history
Ctrl-D also exits. Ctrl-C during a reply stops it and drops that user turn.
/reset starts a new conversation folder (<started>_<model>_2, ...), seeded again if --seed_file
was given. /undo can remove seeded turns too.

Saved unless --no-save:
    transcripts/<model>/manual/<started>_<model>/conversation.json
    transcripts/<model>/manual/<started>_<model>/states/turn_001.pt

Generation uses the model's own generation_config.json; only max_new_tokens is set here, plus an
optional repetition penalty (off by default):
    --repetition_penalty 1.1                      # penalize tokens repeated within this reply (CoT included)
    --repetition_penalty 1.1 --penalty_scope all  # also tokens anywhere in the history (HF's default)
Qwen3's chat template drops <think> blocks from earlier turns, so history holds only final
responses; the CoT is kept separately in the saved transcript.
"""

import argparse
import time
from pathlib import Path

import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

from utils.conversation import RecordedConversation
from utils.activations import get_layers
from utils.interventions import add_intervention_args, build_interventions, condition_label, load_spec, resolve_spec
from utils.llm import format_chat
from utils.paths import transcripts_dir
from utils.resume import load_seed, seed_conversation

SYSTEM_PROMPT = None   # None: no system prompt (the paper's setting for the target)
MAX_NEW_TOKENS = 2048  # thinking models use a lot of tokens on the CoT

DIM, RESET = "\033[2m", "\033[0m"
load_dotenv(".env")  # HF_TOKEN, for gated models


class ThinkStreamer(TextStreamer):
    """Streams tokens to stdout, dimming everything inside <think>...</think>."""

    def __init__(self, tokenizer, in_think=False):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.in_think = in_think
        if in_think:
            print(DIM, end="", flush=True)

    def on_finalized_text(self, text, stream_end=False):
        if "<think>" in text:
            self.in_think = True
            text = text.replace("<think>", DIM + "<think>")
        if "</think>" in text:
            self.in_think = False
            text = text.replace("</think>", "</think>" + RESET)
        print(text, end="" if not stream_end else RESET + "\n", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_id", default="Qwen/Qwen3-8B")
    p.add_argument("--device", default="cpu", help="cpu, cuda, cuda:1, ... (check nvidia-smi first)")
    p.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"],
                   help="auto = bfloat16 on GPU, float32 on CPU")
    p.add_argument("--system", default=SYSTEM_PROMPT, help="system prompt text")
    p.add_argument("--system_file", type=Path, help="read the system prompt from a file")
    p.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False,
                   help="Qwen3 enable_thinking (ignored by templates that don't use it)")
    p.add_argument("--repetition_penalty", type=float, help=">1.0 penalizes repeats (CTRL-style); default off")
    p.add_argument("--penalty_scope", default="reply", choices=["reply", "all"],
                   help="reply = only tokens generated this turn; all = whole context incl. history")
    p.add_argument("--seed", type=int, help="fix sampling for reproducibility (seeded per turn)")
    p.add_argument("--save", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out_dir", type=Path,
                   help="where conversations go (default: transcripts/<model>/manual)")
    p.add_argument("--seed_file", type=Path, help="saved conversation / transcript to resume from")
    p.add_argument("--seed_turns", type=int, help="how many of its turns to use (default: all)")
    p.add_argument("--seed_mode", default="copy", choices=["copy", "regenerate"])
    add_intervention_args(p)
    args = p.parse_args()
    spec = load_spec(args.interventions) if args.interventions else None

    system = args.system_file.read_text().strip() if args.system_file else args.system
    dtype = (torch.float32 if args.device == "cpu" else torch.bfloat16) if args.dtype == "auto" \
        else getattr(torch, args.dtype)
    model_name = args.model_id.split("/")[-1]
    out_dir = args.out_dir or transcripts_dir(args.model_id) / "manual"
    seed = load_seed(args.seed_file) if args.seed_file else None

    print(f"Loading {args.model_id} on {args.device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=dtype).to(args.device).eval()
    spec = resolve_spec(spec, len(get_layers(model)))
    interventions = build_interventions(spec, model, tokenizer, args.model_id)
    if interventions:
        print(f"Interventions: {condition_label(spec)} ({args.interventions})")

    started = time.strftime("%Y%m%d-%H%M%S")
    n_convs = 0

    def streamer_for(messages):
        # Dim from the start if the template itself opens the CoT (prompt ends with <think>).
        prompt = format_chat(tokenizer, messages, enable_thinking=args.thinking)
        return ThinkStreamer(tokenizer, in_think=prompt.rstrip().endswith("<think>"))

    def before_seeded(i, t):
        print(f"\033[1myou>\033[0m {t.user}")
        if args.seed_mode == "regenerate":
            print("\033[1mmodel>\033[0m ", end="", flush=True)

    def after_seeded(rec):
        if args.seed_mode == "copy":
            if rec.get("thinking"):
                print(f"{DIM}<think>\n{rec['thinking']}\n</think>{RESET}")
            print(f"\033[1mmodel>\033[0m {rec['response']}")
        print()

    def new_conversation():
        nonlocal n_convs
        n_convs += 1
        conv_id = f"{started}_{model_name}" + (f"_{n_convs}" if n_convs > 1 else "")
        conv = RecordedConversation(
            model, tokenizer, out_dir if args.save else None, conv_id=conv_id, system=system,
            enable_thinking=args.thinking, max_new_tokens=args.max_new_tokens, seed=args.seed,
            repetition_penalty=args.repetition_penalty, penalty_scope=args.penalty_scope,
            interventions=interventions,
            config={"source": "scripts.conversations.manual", "device": args.device, "dtype": str(dtype),
                    "system_file": args.system_file and str(args.system_file),
                    "condition": condition_label(spec),
                    "interventions_file": args.interventions and str(args.interventions),
                    "interventions_spec": spec})
        if seed:
            print(f"(seeding {args.seed_turns or len(seed)} turns from {args.seed_file}, mode={args.seed_mode})\n")
            seed_conversation(conv, seed, args.seed_turns, mode=args.seed_mode,
                              before_turn=before_seeded, on_turn=after_seeded,
                              streamer_factory=(lambda: streamer_for(conv.history + [{"role": "user", "content": "x"}]))
                              if args.seed_mode == "regenerate" else None)
        return conv

    saved = []   # conversations with at least one turn, for the exit message

    def close(conv):
        if args.save and conv.turns:
            saved.append(conv)

    conv = new_conversation()
    print("Ready. /exit /reset /undo /history\n")
    while True:
        try:
            user = input("\033[1myou>\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user == "/exit":
            break
        if user == "/reset":
            close(conv)
            conv = new_conversation()
            print("(history cleared; new conversation)\n")
            continue
        if user == "/undo":
            if conv.turns:
                conv.undo()
                print("(removed last exchange)\n")
            continue
        if user == "/history":
            for m in conv.history:
                print(f"[{m['role']}] {m['content']}\n")
            continue

        streamer = streamer_for(conv.history + [{"role": "user", "content": user}])
        print("\033[1mmodel>\033[0m ", end="", flush=True)
        try:
            turn = conv.step(user, meta={"source": "manual"}, streamer=streamer)
        except KeyboardInterrupt:  # Ctrl-C stops a runaway generation; nothing is recorded for that turn
            print(RESET + "\n(interrupted)\n")
            continue

        if turn["truncated"]:
            print(f"{RESET}(hit max_new_tokens={args.max_new_tokens}; response may be cut off)")
        print()

    close(conv)
    for c in saved:
        print(f"Saved {len(c.turns)} turns to {c.dir}")


if __name__ == "__main__":
    main()
