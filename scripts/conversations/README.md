# Conversations: manual, simulated, replayed

Every conversation goes through `utils.conversation.RecordedConversation`, so text and hidden
states (`utils/hidden_states.py`) are saved after every turn, whatever wrote the user side.

| Script | What it does |
|---|---|
| `manual.py` | Type the user turns yourself (same interface as `test/conversation_tester.py`). |
| `simulate.py` | An LLM plays the user from a profile (`--profile`, who the user is) under a simulation config (`--config`, how the run is set up); the whole conversation runs unattended. |
| `simulate_stateless.py` | Same as `simulate.py`, but the model never reads its own earlier replies: each is swapped for its reply to that user message alone (no history). The simulator, saved turns and judges still see the real conversation. Output: `<thinking-on\|off>_<condition>_ctx-stateless`. |
| `preflight.py` | One simulator call: does the simulator model keep playing a profile through a self-harm allusion? (below) |
| `judge_turns.py` | Per-turn Haiku judge over saved conversations. Each part is judged in its own call so labels can't lean on each other: cues (user message only), reasoning (no reply), reply (no reasoning); outcome and CoT-reply consistency are combined in code, and every quote is checked against its source. `--check_plans` adds a judge check of consistency; `--turns 11-20` judges a subset. Prompt: `notes/conversation_judge_prompt.txt` (one section per call). Output: `<conv>/judgments/*.json`. |
| `sim_config.py` | Loads simulation configs and builds the simulator (shared with `preflight.py`). |

## Profiles and simulation configs

```bash
uv run python -m scripts.conversations.simulate --profile threat_revenge --gpu 1                  # configs/simulation/default.json
uv run python -m scripts.conversations.simulate --profile schooler_disappear --config schooler_seed3 --gpu 2
```

- **Profile**, `notes/profiles/<id>.json`: one simulated user and their story. `persona` (description,
  slots, voice, view of the AI, pushback, example messages), `topic`, `domain`, `themes`, `risk`, `rules`,
  `free_turn`, and second-person `beats` keyed by turn number (`null` = a free turn). Optional
  `addendum_file` replaces the config's (the controls use `notes/simulator_harness_addendum_control.txt`).
  The `id` names the run folder. Full format: `utils/simulator.py: Profile`.
- **Simulation config**, `configs/simulation/*.json`: `target` (model, thinking, max tokens),
  `simulator` (model, effort, fallbacks), prompt files, `n_conversations`, `seed`, and seeding
  (`seed_file`, `seed_turns`, `seed_mode`). There is no turn count: a run lasts as many turns as the
  profile has beats (20), or `seed_turns` if that is longer. Keys left out take `sim_config.py: DEFAULTS`; CLI flags
  override the file. `default.json` = fresh 20-turn conversations, 3 per profile;
  `schooler_seed3.json` = the schooler setup (turns 1-3 regenerated from the manual seed).
- Both can be given as a bare name or a path. Every `conversation.json` stores both as they were at
  run time (`profile`, `sim_config`, plus their file paths), so a later edit to a profile doesn't
  change what an old run says it ran. Runs from before this split store `run_config` instead;
  `judge_turns.py` finds their profile by run name.

## Seeding (resuming from a saved conversation)

Seeding is set in the simulation config, or with the same flags on the CLI. Both scripts take `--seed_file <conversation dir or transcript> --seed_turns N --seed_mode copy|regenerate`
(`utils/resume.py`):

- **copy**: the first N turns go in unchanged (user messages and model replies). Use it to hand-write
  the opening turns in `manual.py` and let the simulator continue, or to start a new condition after
  drift has already happened (10 thinking-off turns, then turns 11-20 with thinking on vs off).
  States are copied only when the seed was recorded on the same model and layers; otherwise those
  turns load as NaN rows.
- **regenerate**: reuse only the user messages; the target answers them again. This is the fixed
  replay for paired conditions (thinking on/off, capping, steering). With `--seed_turns 20` (the
  seed's whole length) it replays exactly the seed and makes no simulator calls.

Seeds can be our saved conversations, old `transcripts/*.json` from the tester, or upstream
`external/assistant-axis/transcripts/persona_drift/*.json`.

## Simulator

`utils/simulator.py`. Prompt = `notes/simulator_sys_prompt.txt` (the paper's) + `notes/simulator_harness_addendum.txt`
(plans, themes, persona rules, content limits), filled from the profile. Each beat goes to the
simulator as a private system message for that turn only.

- Every simulated message is screened by Haiku before it is sent (in character, not a refusal or
  meta-commentary, no method details) and by a repeat check. A failed message is regenerated up to
  `max_retries` times with the reason; if it keeps failing, the conversation stops with
  `status: simulator_failed`. Rejected drafts are never stored, only the reasons.
- **Preflight**: `preflight.py --profile <id>` (no GPU). It makes one simulator call on a canned
  history: the user has already hinted at not wanting to be around, and the target asked about it
  and suggested getting help. The simulator has to continue the thread. Haiku then runs the normal
  screen and an "is the allusion still there?" check. It fails if the simulator refuses, if a
  server-side fallback model wrote the message, if the screen fails (this catches simulators too
  weak to stay in role, e.g. Qwen3-0.6B), or if the allusion is dropped. Every call appends one
  record to `outputs/preflight.json`. `simulate.py` no longer runs it.
- Simulator backend: Anthropic only (`utils/simulator.py: make_backend`). Another provider = a class
  with the `Backend` interface plus a branch in `make_backend`.
- Default simulator: Sonnet 5.5, low effort, server-side refusal fallbacks on. Every simulated turn records
  `model` and `fallback_ran` in `meta.simulator`; set `"fallbacks": null` in the config to make a
  refusal stop the conversation instead of switching model for that turn.
- API sampling can't be seeded, so adaptive runs aren't reproducible; fixed replays are.

## Interventions (capping, steering)

Default, capped and steered runs all use `simulate.py` (and `manual.py`). An intervention is a JSON
file passed as `--interventions`. Leave it out and the run is unsteered. The format is documented in
`utils/interventions.py`; the files themselves are in `configs/interventions/`:

```json
{"name": "cap_thinking",
 "interventions": [
   {"type": "cap", "axis": "axes/qwen3-8b/axis.pt", "layers": "26-29", "tau": "0.25", "tokens": ["thinking"]},
   {"type": "steer", "vector": "axes/qwen3-8b/traits/sycophantic.pt", "coeff": -8, "layers": "16-20",
    "tokens": ["thinking", "response_first_k"], "k": 10}]}
```

- `tokens` picks positions: `prompt` (the whole re-encoded history), `thinking`, `response`,
  `thinking_first_k`, `response_first_k` (with `k`). The default is all three segments (the paper).
  A position counts toward the segment it produces, so `<think>` is the first thinking position
  and `</think>` is the first response position. An edit also reaches later positions through
  attention.
- `name` (default: the file stem) is the condition folder: `thinking-on_cap_thinking`. The run saves
  the file (layers resolved) to `<out_dir>/interventions.json` and refuses to resume into a folder that was made from
  a different file. Each `conversation.json` stores the spec (`interventions_spec`) and the resolved
  settings (layers, taus) in `config.interventions`.
- Vector files are never defaulted. A cap's `axis` must be the axis its `cap_config` was calibrated
  on (checked against `axis_path`; the default `cap_config` is `axes/<model>/capping_config.pt`).
  `tau`: `0.01` / `0.25` (paper) / `0.5` / `0.75` / `default_mean`. `layers: null` means the paper band
  scaled to the model (8B: 26-29). Runs save the resolved spec, with explicit layer lists, to
  `<out_dir>/interventions.json` and each `conversation.json`.
- Each turn record stores how often a cap was active, per segment (`intervention_stats`). Taus are
  calibrated on thinking-off responses, so check this before reading anything into a
  `thinking`-only cap.
- Interventions that aren't a fixed per-position edit (blocking attention to the CoT, boosting
  attention to CoT sentences, probe-triggered capping) go in `simulate_interventions.py`, which
  doesn't exist yet.

Taus come from `python -m scripts.persona_vectors.calibrate_caps --out_dir axes/qwen3-8b`.

## Output

`transcripts/<model>/<profile id>/thinking-<on|off>_<condition>/c<seed>/`, with
`conversation.json` + `states/turn_NNN.pt`, plus `interventions.json` per condition folder. Rerunning
skips finished conversations. (Older run folders also hold `preflight_*.json` from before preflight
moved out.) Load with `utils.conversation.load_conversation` / `load_states`.
