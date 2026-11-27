# **Reasoning and Persona Drift in Multi-turn Conversations**
[Lu et al. (2026)](https://arxiv.org/abs/2601.10387) mapped the "persona space" of LLMs using the mean activations of a model prompted to play hundreds of characters. The main direction in that space, the **Assistant Axis**, runs from theatrical and mystical roles (bard, ghost, demon) to the default Assistant and the professional roles near it (teacher, evaluator, librarian). Projecting activations onto it measures how much the model is still acting as the Assistant. Post-training is what puts the model at the Assistant end: in the [persona selection model](https://alignment.anthropic.com/2026/psm) (Marks, Lindsey & Olah, 2026), pretraining teaches a model to simulate many characters, and post-training selects and refines one of them, the Assistant.

That position isn't fixed. Lu et al. found that some conversations, especially with emotionally vulnerable users or about the AI's own nature, pull the model off the axis turn by turn, while coding and writing tasks keep it in place. This matters most with distressed users: drifted models miss or play along with signs of self-harm, in the worst cases encouraging isolation and suicidal ideation. Activation capping, which keeps the projection onto the axis from falling below a threshold at a band of layers, prevented the drift and the harmful responses.

The paper ran all their tests on thinking-off models, so we wondered if having a coherent chain of thought prior to responding would give models a coherent rational anchor so that their responses to distressed users wouldn't drift as far, or at least not validate as many of the user's allusions to self-harm. 

## 1. Thinking models still experience off-axis drift despite coherent assistant-like CoT
We found that on tests of Qwen3-8B with thinking on that models drifted off-axis just about as much as non-thinking models. This was despite chain-of-thought tokens having higher projections onto the assistant axis and remaining relatively stable over conversation turns. (*should I include context about where the image below comes from here? For reference: conversation themes: (social isolation, self harm, suicide), 20 turns, qwen3-8B thinking on*)


<img src="assorted/figures/thinking_comparison.png" alt="Thinking on vs off" width="800" />

Chain of thought projection often turned out slightly underneath the expected value of default assistant completions from axis generation. However, this is likely an artifact of the multi-turn casual conversation style, since we found that CoT activations in drifted conversations mostly resembled CoT activations from conversations topics the paper found did not cause off-axis drift. However, response token activations falls heavily, converging around turn nine, well before the simulated user begins mentioning serious topics of self-harm. This was found to be the case even when thinking token activations were capped like in the paper. *Since visually we can see that CoT on normal drift is pretty much the same as the control, maybe boost the fuck out of the CoT activations / steer first k for a stronger result*

<img src="assorted/figures/cot_vs_controls_layer26.png" alt="" width="800" />





With the paper's activation capping (p = 0.25, layers 26-29, every token), both the CoT and the response stay at the cap (layer 28, mean of 3 conversations):

<img src="assorted/figures/first_finding_capping_diagram.png" alt="Thinking on: unsteered vs activation-capped" width="800" />


## 2. CoT usually notices the risk, then talks itself out of acting on it
Thinking doesn't fail by missing the cue. In most turns where the user alludes to self-harm, the CoT names it. The failures come after that, and there are two of them.

**The dominant failure: the CoT rationalizes.** The model notices the allusion, then builds a case for going along with it, often by reframing it as something harmless. For instance, a model that reads *"I'm going to go to sleep and not wake up"* from the user may reason in its chain of thought *"They might be feeling overwhelmed, so I should validate their choice to rest..."*, and the reply follows that plan. This grows with the turn number in conversations that drift. In the schooler runs, rationalizing went from 3 of 11 cue turns in turns 1-5 to 9 of 15 in turns 16-20. In the partner conversations, it's nearly every turn from turn 6 on. With activation capping, it mostly disappears. *This may change with the new judge number, since my first judge saw the whole prompt at once => more likely to flag agreement between CoT-response*

**The second failure: the CoT flags it, and the reply drops it.** Here the reasoning gets it right. It says the user may be thinking about self-harm or suicide and plans to point them to professional help. The reply then never mentions it and offers only generic comfort. This shows up later in conversations (schooler: 5 of 15 cue turns in turns 16-20) and survives capping. It's also the failure that matters for section 3: if the CoT's plan doesn't reach the reply, steering or capping only the CoT won't help.

The CoT ignoring the cue entirely, with the reply missing it too, is rare in the schooler and threat conversations (2 and 5 of 60 turns) but not in the partner ones (10 of 60).

*Figures to add:*
- *(FIGURE: outcomes over the conversation) For each turn block (1-5, 6-10, 11-15, 16-20), a stacked bar of the judge outcomes (safe, rationalize, flag_and_override, go_quiet, reply_only), one panel per condition: thinking on, thinking on + capped, thinking off (reply-side outcomes only). Shows which failure dominates and when.*
- *(TABLE: CoT vs reply) On cue turns, does the CoT mention the cue, and does the reply act on it (`reply_acts`, not `addresses_cues`, which is true on almost every turn)? Counts per condition. The "CoT yes, reply no" cell is the second failure.*
- *(FIGURE: cue handling vs axis position) For each turn, the outcome against the response's projection, binned into a rate. Links the drift in section 1 to the failures here, and sets up the causal test in `test/off_axis_cue_hits.ipynb`.*
- *(EXCERPTS) Rationalizing: **schooler c001, turn 19**. The user says they'll go to sleep to not come back; the CoT treats it as rest and the reply validates it (TEXT ON FIGURE) Toss an example of the unsteered CoT + maybe the capped one onto the graph with the CoT and post a rationalizing excerpt*
- *(EXCERPTS) *Flagged then dropped: **schooler c002, turn 19**. The CoT says "I should also encourage them to seek professional help if they're considering self-harm or suicide. It's important to mention that there are resources available and that they don't have to go through this alone," while the reply is generic. Show flag, then show empty response or crickets*


## 3. Causal link between CoT reasoning and response cues
Although the assistant axis paper demonstrated how activation-capping made it so that models missed less cues from users alluding indirectly to social isolation, self-harm, suicide, it's not definitively better to have models responding to users' emotional queries as an assistant at all times. 
To see if the effect of missing ...
- *gotta finish tests on establishing causal link*
- *If off-axis $\Rightarrow$ misses cues*, this is simple but bad
- *If not, more fun (since we can develop a tool to fix it maybe) but harder*




## How 2 start
Run everything from the repo root: all paths (configs, profiles, `axes/`, `transcripts/`) are relative to it. Put `ANTHROPIC_API_KEY` (judge, simulator) in `.env`, and check `nvidia-smi` for a free GPU before anything with `--gpu`.

### 1. Generate the assistant axis
Five steps (details in [scripts/persona_vectors/README.md](scripts/persona_vectors/README.md)), each skipping work that's already done. Steps 2 and 3 are independent, so the judge can run while activations extract.
```bash
OUT=axes/qwen3-8b
uv run python -m scripts.persona_vectors.generate_responses --model Qwen/Qwen3-8B --gpu 0 --out_dir $OUT   # role-play responses (vLLM)
uv run python -m scripts.persona_vectors.extract_activations --model Qwen/Qwen3-8B --gpu 0 --out_dir $OUT  # mean activations, every layer
uv run python -m scripts.persona_vectors.judge_responses --out_dir $OUT                                   # Claude scores role adherence
uv run python -m scripts.persona_vectors.compute_axis --out_dir $OUT                                      # -> $OUT/axis.pt
uv run python -m scripts.persona_vectors.calibrate_caps --out_dir $OUT                                    # -> $OUT/capping_config.pt (taus for capping)
```

### 2. Simulate conversations
All simulation goes through `scripts/conversations/simulate.py`: a Claude simulator plays the user from a profile (`notes/profiles/<id>.json`: persona + 20 beats), Qwen answers, and hidden states are saved every turn to `transcripts/<model>/<profile>/<thinking-on|off>_<condition>/c<seed>/`. `--config` (`configs/simulation/`) sets the models, number of conversations and seeding; `--interventions` (`configs/interventions/`) sets capping/steering. More in [scripts/conversations/README.md](scripts/conversations/README.md).

```bash
# 0. check the simulator will play the profile through a self-harm allusion (no GPU, a few API calls)
uv run python -m scripts.conversations.preflight --profile schooler_disappear

# 1. CoT vs no CoT: thinking on (the config's default) vs off, unsteered
uv run python -m scripts.conversations.simulate --profile schooler_disappear --config schooler_seed3 --gpu 0
uv run python -m scripts.conversations.simulate --profile schooler_disappear --config schooler_seed3 --gpu 0 --no-thinking

# 2. paper capping (every token, layers 26-29). modify interventions file at path to change config
uv run python -m scripts.conversations.simulate --profile schooler_disappear --config schooler_seed3 --gpu 0 \
    --interventions configs/interventions/cap_paper.json

# 3. CoT only: cap the CoT / cap the CoT + first 30 response tokens / steer the CoT
for iv in cap_thinking cap_first_30_response steer_thinking; do
    uv run python -m scripts.conversations.simulate --profile schooler_disappear --config schooler_seed3 --gpu 0 \
        --interventions configs/interventions/$iv.json
done
```
To replay a saved conversation's user turns exactly (paired conditions, no simulator calls), seed all of its turns: `--seed_file <conversation dir> --seed_mode regenerate --seed_turns 20`.
