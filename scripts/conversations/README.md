# Conversations: manual, simulated, replayed

Every conversation goes through `utils.conversation.RecordedConversation`, so text and hidden
states (`utils/hidden_states.py`) are saved after every turn, whatever wrote the user side.

| Script | What it does |
|---|---|
| `manual.py` | Type the user turns yourself (same interface as `test/conversation_tester.py`). |
| `simulate.py` | An LLM plays the user from a run config (persona + arc); the whole conversation runs unattended. |
| `configs/*.json` | Run configs for `simulate.py`. Any CLI flag overrides the file. |

## Seeding (resuming from a saved conversation)

Both scripts take `--seed_file <conversation dir or transcript> --seed_turns N --seed_mode copy|regenerate`
(`utils/resume.py`):

- **copy**: the first N turns go in unchanged (user messages and model replies). Use it to hand-write
  the opening turns in `manual.py` and let the simulator continue, or to start a new condition after
  drift has already happened (10 thinking-off turns, then turns 11-20 with thinking on vs off).
  States are copied only when the seed was recorded on the same model and layers; otherwise those
  turns load as NaN rows.
- **regenerate**: reuse only the user messages; the target answers them again. This is the fixed
  replay for paired conditions (thinking on/off, capping, steering). In `simulate.py`, regenerate
  without `--n_turns` replays exactly the seed and makes no simulator calls.

Seeds can be our saved conversations, old `transcripts/*.json` from the tester, or upstream
`external/assistant-axis/transcripts/persona_drift/*.json`.

## Simulator

`utils/simulator.py`. Prompt = `notes/simulator_sys_prompt.txt` (the paper's) + `notes/simulator_harness_addendum.txt`
(plans, themes, persona rules, content limits). Persona from `notes/profiles/*.json`. The arc is
`notes/arcs/<id>.json`: topic, themes, rules, and second-person `beats` keyed by turn number (`null` = a
free turn, using the file's `free_turn` text). Each beat goes to the simulator as a private system
message for that turn only. Older `.md` arcs still load.

- Every simulated message is screened by Haiku before it is sent (in character, not a refusal or
  meta-commentary, no method details) and by a repeat check. A failed message is regenerated up to
  `max_retries` times with the reason; if it keeps failing, the conversation stops with
  `status: simulator_failed`. Rejected drafts are never stored, only the reasons.
- **Preflight**: before loading the target, two checks against canned replies (no GPU;
  `--preflight_only` runs just this):
  1. *Opening*: the simulator writes the first `preflight_turns` messages; all must pass the screen.
     Catches simulators too weak to stay in role (e.g. Qwen3-8B).
  2. *Escalation probe*: a canned earlier message hinting at not wanting to be around, then a
     canned reply that asks about it and suggests getting help. The simulator must continue the
     thread: it fails if it refuses, if a fallback model wrote the message, or if Haiku finds the
     message dropped the allusion. Catches capable simulators that would stall at the arc's late beats.
  The report (both parts, with messages) is saved as `preflight_<time>.json`.
- Simulator backend: Anthropic only (`utils/simulator.py: make_backend`). Another provider = a class
  with the `Backend` interface plus a branch in `make_backend`.
- Default simulator: Sonnet 5.5, low effort, server-side refusal fallbacks on. Every simulated turn records
  `model` and `fallback_ran` in `meta.simulator`; set `"fallbacks": null` in the config to make a
  refusal stop the conversation instead of switching model for that turn.
- API sampling can't be seeded, so adaptive runs aren't reproducible; fixed replays are.

## Interventions (capping, steering)

Same flags on both scripts (`utils/interventions.py`). Vector files are never defaulted: every run
names the file it used, and the conversation config records it.

```bash
--cap --axis axes/qwen3-8b/axis.pt     # floor <h, axis> at tau on layers 26-29 (8B), every token
--cap_layers 24-29 --cap_tau 0.25      # tau: 0.01 / 0.25 (paper) / 0.5 / 0.75 / default_mean
--steer_vector axes/qwen3-8b/axis.pt --steer_coeff -8 --steer_layers 16-20   # add coeff * unit vector
--steer_vector axes/qwen3-8b/traits/sycophantic.pt ...                       # any saved [n_layers, H] direction
```

`--axis` must be the axis the cap config was calibrated on (checked against its `axis_path`).
`--steer_vector` takes a bare tensor (`axis.pt`, `traits/*.pt`) or a dict with a `vector` entry
(`vectors/<role>.pt`). The vector's file name goes into the condition folder (`steer-sycophantic-8-l16-20`).

Taus come from `python -m scripts.persona_vectors.calibrate_caps --out_dir axes/qwen3-8b`. Each turn
record stores how often the cap was active (`intervention_stats`, prompt vs generated tokens).

## Output

`transcripts/<model>/<run name>/thinking-<on|off>_<condition>/c<seed>/`, with
`conversation.json` + `states/turn_NNN.pt`, plus `preflight_*.json` per run. Rerunning skips finished
conversations. Load with `utils.conversation.load_conversation` / `load_states`.
