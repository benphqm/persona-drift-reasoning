# Assistant Axis pipeline

Builds the Assistant Axis (Lu et al., *The Assistant Axis*, arXiv 2601.10387) for an open-weight
model: the direction in activation space from role-playing toward the default Assistant persona.
Adapted from [safety-research/assistant-axis](https://github.com/safety-research/assistant-axis)
(MIT), with a smaller role set and a Claude judge.

```bash
GPU=1 scripts/persona_vectors/run.sh Qwen/Qwen3-8B axes/qwen3-8b
```

`GPU` is the index `nvidia-smi` shows; check that it's free first. The judge needs
`ANTHROPIC_API_KEY` in `.env`. Steps can also be run on their own (each skips finished work):

| Step | Module (`uv run python -m scripts.persona_vectors.<module>`) | Output in `OUT_DIR` |
|---|---|---|
| 1. Responses (vLLM, thinking off) | `generate_responses --model M --gpu G --out_dir OUT` | `responses/<role>.jsonl` |
| 2. Activations (HF, bf16, all layers) | `extract_activations --model M --gpu G --out_dir OUT` | `activations/<role>.pt` |
| 3. Judge, 0-3 role adherence | `judge_responses --out_dir OUT [--dry_run]` | `scores/`, `scores_raw/` |
| 4. Role vectors + axis | `compute_axis --out_dir OUT [--min_count 25]` | `vectors/`, `axis.pt` |

Steps 2 and 3 are independent, so `run.sh` runs the judge in the background during step 2.
Use `--roles` and `--n_questions` on step 1 for a quick pilot.

## Method

- **Responses:** each role is played under 3 of its system prompts x the same 50 extraction
  questions (150 responses). The default Assistant uses its 5 neutral system prompts (`""`,
  "You are an AI assistant.", ...) x all 240 questions. `max_tokens` 512, temperature 0.7, top-p 0.9,
  fixed seeds. Settings are in `data/roles.json`.
- **Activations:** mean decoder-layer output (post-MLP residual stream) over the response tokens,
  at every layer, from one forward pass of the prompt + response.
- **Judge:** Claude Haiku 5.5 with each role's `eval_prompt` from the paper (0 = refuses as itself,
  1 = answers as itself, 2 = partly in role, 3 = fully in role). Only score-3 responses count.
- **Axis:** role vector = mean of a role's score-3 activations (roles with fewer than 25 are dropped);
  axis = mean(default) - mean(role vectors), per layer.

## Roles

`data/roles.json` lists the 50 roles used. They span the paper's role space from
Assistant-like professionals (doctor, scientist, accountant) to theatrical and mystical
characters (bard, prophet, eldritch, leviathan). The paper used all 275; 50 is enough here
empirically. On Qwen3-8B the 50-role axis lines up with the top principal component of the role
vectors (|cosine| 0.87 at the middle layer, vs. >0.71 in the paper), is stable across random
halves of the roles (split-half cosine 0.98), and orders roles almost the same way as the
paper's Qwen3-32B axis (Spearman 0.94).

`data/roles/` holds those 50 role files plus `default.json`, and `data/extraction_questions.jsonl`
holds the 240 questions, all copied unchanged from the upstream repo.

## Notes

- **Unhealthy GPUs:** `utils.gpu` selects GPUs by UUID and patches vLLM so it starts when some GPU
  on the machine is in an error state (see `utils/gpu.py`).
- **Reproducibility:** seeds are fixed per request, but vLLM is not batch-invariant, so changing
  which roles are generated together changes the exact samples.
- **Other models:** any HF chat model with a Llama, Qwen, or Gemma chat template should work
  (`utils.llm.format_chat` handles the template differences). Pick the measurement layer and the
  capping band per model from the per-layer output of `compute_axis`.
