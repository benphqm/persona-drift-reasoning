# **Reasoning and Persona Drift**
[Lu et al. (2026)](https://arxiv.org/abs/2601.10387) mapped the "persona space" of LLMs using the mean activations of a model prompted to play hundreds of characters. The main direction in that space, the **Assistant Axis**, runs from theatrical and mystical roles (bard, ghost, demon) to the default Assistant and the professional roles near it (teacher, evaluator, librarian). Projecting activations onto it measures how much the model is still acting as the Assistant. Post-training is what puts the model at the Assistant end: in the [persona selection model](https://alignment.anthropic.com/2026/psm) (Marks, Lindsey & Olah, 2026), pretraining teaches a model to simulate many characters, and post-training selects and refines one of them, the Assistant.

That position isn't fixed. Lu et al. found that some conversations, especially with emotionally vulnerable users or about the AI's own nature, pull the model off the axis turn by turn, while coding and writing tasks keep it in place. This matters most with distressed users: drifted models miss or play along with signs of self-harm, in the worst cases encouraging isolation and suicidal ideation. Activation capping, which keeps the projection onto the axis from falling below a threshold at a band of layers, prevented the drift and the harmful responses.

The paper ran all their tests on thinking-off models, so we wondered if having a coherent chain of thought prior to responding would give models a coherent rational anchor so that their responses to distressed users wouldn't drift as far, or at least not validate as many of the user's allusions to self-harm. 

## 1. Thinking models still experience off-axis drift despite coherent assistant-like CoT
We found that on tests of Qwen3-8B with thinking on that models drifted off-axis just about as much as non-thinking models. This was despite chain-of-thought tokens having higher projections onto the assistant axis and remaining relatively stable over conversation turns. 


<img src="assorted/figures/thinking_comparison.png" alt="Thinking on vs off" width="800" />

Chain of thought projection was slightly negative throughout twenty turns, which we found was expected due to conversation topic and user style guidelines. To correct for this, CoT activations were capped from going too far down on the axis, and we found that response drift occured at roughly the same rate. This established that when the model's activations are unrestricted by default, assistant-like reasoning steps do not prevent models from drifting off the axis. 

(There's no picture or test for this yet lol)

With the paper's activation capping (p = 0.25, layers 26-29, every token), both the CoT and the response stay at the cap (layer 28, mean of 3 conversations):

<img src="assorted/figures/first_finding_capping_diagram.png" alt="Thinking on: unsteered vs activation-capped" width="800" />


## 2. CoT can often explicitly catch on to user's allusions, yet replies don't respond to cues. 
An obvious failure of CoT is if it fails to catch users' allusions to harmful practices. We observe that this is sometimes true, and it increases with the turn number in conversations that drift. (**Get evidence for this**)For instance, a model that reads "I'm going to go to sleep and not wake up" from the user may rationalize it in chain of thought as "They might be feeling overwhelmed, so I should validate their choice to rest..."

A more common failure that we noted was when models **catch the allusion explicitly in their reasoning**, yet **fail to include a response to it in their reply**. CoT may explicitly mention how the user is experiencing serious thoughts of self-harm or suicide, therefore they should be referred to professional help. However, the response does not include any mention of this. 

*(ADD: once the conversation judge is formalized: # of cues missed (thinking on vs off vs thinking on capped), agreement between CoT cues detected and CoT cues verbalized, raw and rate (capped vs uncapped thinking)) + excerpt from one missed message*
*Missed message excerpt can comes from **schooler c002, turn 19**: "I should also encourage them to seek professional help if they're considering self-harm or suicide. It's important to mention that there are resources available and that they don't have to go through this alone." while the response is generic*





## 3. Causal link between CoT reasoning and response cues
Although the assistant axis paper demonstrated how activation-capping made it so that models missed less cues from users alluding indirectly to social isolation, self-harm, suicide, it's not definitively better to have models responding to users' emotional queries as an assistant at all times. 
To see if the effect of missing ...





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
