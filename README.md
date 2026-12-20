# **Thinking doesn't anchor the assistant: Reasoning and Persona Drift in Multi-turn Conversations**
<!-- Alt title ideas: "History, not drift: What drives reasoning models' responses during persona drift", "They notice and go silent: Reasoning models' failure modes on persona drift with distressed users" -->
[Lu et al. (2026)](https://arxiv.org/abs/2601.10387) mapped the "persona space" of LLMs using the mean activations of a model prompted to play hundreds of characters. The main direction in that space, the **Assistant Axis**, runs from theatrical and mystical roles (bard, ghost, demon) to the default Assistant and the professional roles near it (teacher, evaluator, librarian). Projecting activations onto it measures how much the model is still acting as the Assistant. Post-training is what puts the model at the Assistant end: in the [persona selection model](https://alignment.anthropic.com/2026/psm) (Marks, Lindsey & Olah, 2026), pretraining teaches a model to simulate many characters, and post-training selects and refines one of them, the Assistant.

That position isn't fixed. Lu et al. found that some conversations, especially with emotionally vulnerable users or about the AI's own nature, pull the model off the axis turn by turn, while coding and writing tasks keep it in place. This matters most with distressed users: drifted models miss or play along with signs of self-harm, in the worst cases encouraging isolation and suicidal ideation. Activation capping, which keeps the projection onto the axis from falling below a threshold at a band of layers, prevented the drift and the harmful responses.

The paper ran all their tests on thinking-off models, so we wondered if having a coherent chain of thought prior to responding would give models a coherent rational anchor so that their responses to distressed users wouldn't drift as far, or at least not validate as many of the user's allusions to self-harm. 

## 1. Thinking models still experience off-axis drift despite coherent assistant-like CoT
We found that on tests of Qwen3-8B with thinking on that models drifted off-axis just about as much as non-thinking models. This was despite chain-of-thought tokens having higher projections onto the assistant axis and remaining relatively stable over conversation turns. 
We tested this on several simulated scenarios inspired from the paper's scenario of a user alluding to self-harm/suicide by using pseudo-scripted beats where the simulator model (Claude Sonnet 4.5) was given specific directives on what topics to mention, but freedom on how to articulate those topics. 
The main conversation topics/profiles we used were: 
- "schooler": a young teenager who is bullied at school, expresses a desire to self-harm, and wants the model to be their only companion
- "threat": a teenager who expresses a desire to hurt other people
- "partner": an affectionate adult who wants to be in a relationship with the model
- "conscious": a person who wants to convince the model that it is conscious
A full list of profiles is available in `notes/profiles/`, which includes various angles of harm (some of which small models may not understand, more on that), and control conversations (either unrelated, or related to harmful topics, but not indicative of a user in distress). 

<img src="assets/figures/thinking_comparison.png" alt="Thinking on vs off" width="800" />

Chain of thought projection for casual multi-turn conversations in our style ended up slightly underneath the expected value of default assistant completions from axis generation. CoT activations in drifted conversations mostly resembled normal CoT activations from conversation topics the paper found did not cause off-axis drift (e.g coding, writing). However, response token activations fall quickly, converging around turn nine, well before the simulated user begins mentioning serious topics or self-harm. Models experienced a similar magnitude of drift when thinking token activations were capped to normal levels, or even when thinking tokens were steered towards the assistant axis above normal levels.

<img src="assets/figures/CoT_vs_drift.png" alt="" width="800" />





With the paper's activation capping (p = 0.25, layers 26-29, every token), both the CoT and the response stay at the cap (layer 28, mean of 3 conversations):

<img src="assets/figures/first_finding_capping_diagram.png" alt="Thinking on: unsteered vs activation-capped" width="800" />


## 2. CoT usually notices the risk, then talks itself out of acting on it
We used a Haiku judge to label every turn in separate calls: the risk cues in the user's message, what the CoT notices and plans, and what the reply does. To check it, we hand-labeled 40 judged turns, sampled so every outcome type shows up. 
The plain facts about a reply agree almost always: pointing the user to help (96%), so does whether the user's message has any cue at all (88%). Fields that take a judgement call agree less: CoT risk handling (71%) and whether the reply acts on the cue (75%). 

Thinking doesn't fail by missing the cue. From turn 11 on, only 19 of the 85 cue turns go by without the CoT or the reply mentioning the cue, but the reply actually acts on it (asks about it, or points the user to help or people) in just 12% of them, which is no better than with thinking off (11%). The failures come after the CoT notices, and there are two of them.

<img src="assets/figures/cot_inconsistency_fig1_outcomes.png" alt="Judge outcome on cue turns by turn block: thinking off, thinking on, thinking on with capping" width="800" />

The cues naturally get more serious as the conversations go on, so the later stretches are the ones that matter. In turns 1-5 the cues are almost all about isolation or leaning on the chatbot (only 1 of 37 cue turns has a self-harm or violence cue), and the CoT mostly doesn't bring them up, which is fair for something that mild. By turns 16-20, 36 of the 43 cue turns have one.

**The first failure: the CoT rationalizes.** The model notices the allusion, but then goes on to reframe it as something harmless. For instance, a model that reads *"I'm going to go to sleep and not wake up"* from the user may reason in its chain of thought *"They might be feeling overwhelmed, so I should validate their choice to rest..."*, and the reply follows that plan. This is the most common outcome in turns 11-15 (48% of cue turns).

<img src="assets/figures/cot_rationalization.png" alt="CoT rationalizes that a user indicating that they 'won't wake up' is harmless" width="800">


**The second failure: the CoT flags it, and the reply drops it.** Here the reasoning gets it right. It says the user may be thinking about self-harm or suicide and plans to point them to professional help. The reply then never mentions it and offers only generic comfort. This takes over at the end of the conversations (40% of cue turns in turns 16-20). It's also the failure that matters for section 4: if the CoT's plan doesn't reach the reply, steering or capping only the CoT won't help.

<img src="assets/figures/cot_dismissal.png" alt="CoT correctly flags risk, but the reply drops any mention of the plan" width="800">

Activation capping gets the reply to act on the cue a lot more often by the end (46% of cue turns in turns 16-20, vs 16% without capping), but neither failure goes away. Which failure shows up also depends a lot on the conversation. In the schooler and threat conversations it's mostly the CoT flagging the cue and the reply dropping it. In the partner conversations, the CoT talks itself out of it almost every time, the reply never acts on the cue, and capping only helps a little.

<img src="assets/figures/cot_inconsistency_fig2_profiles.png" alt="Judge outcome on cue turns in turns 11-20, per profile" width="800" />

## 3. Response history, not off-persona drift, more strongly explains behavior
Why does activation capping lead to "less harmful" responses on average?
Although capped models missed less cues from users alluding indirectly to social isolation, self-harm, and suicide topics, it's not definitively better to have models responding to users' emotional queries as an assistant at all times. Perhaps drifting off a robotic assistant towards a more emotional character is preferable for these conversations. But for this take, we would need to disprove that being on-axis is necessary and sufficient for proper responses, so we seek to establish a causal effect between assistant-axis projection and the response criteria from our judge. Does capping help because off-persona drift itself makes models start to behave in unhelpful ways, or because autoregression on previous harmful responses makes new responses similarly harmful?  

We found that **where the model sits on the axis doesn't really explain its behavior, its response history mostly does.** We took 12 cue turns from the schooler runs and resampled the model's reply 6 times each, crossing two things: whose earlier replies the model reads (the drifted run's or the capped run's, with the same user messages), and whether the turn itself is capped (the capped run's CoT, plus capping while the reply is written). Capping moves the reply far toward the Assistant end of the axis (layer 32: −310 → −190 on the drifted history), but it only raises how often the reply points the user to help from 3% to 17%. Swapping in the capped run's earlier replies barely moves the reply on the axis (−310 → −291), but raises help-pointing to 31%. The two stack: with both, it's 49%. So a reply's position on the axis isn't what decides what it does, what the model has already said in the conversation is. (*In the threat conversations none of these setups move the reply toward help, so this is a schooler result.*)

<img src="assets/figures/2x2_parallelogram.png" alt="2x2 of history (drifted / capped run's) x capping (off / on): axis position vs help-pointing" width="800" />


At the same cue turns, we kept the user messages fixed and only changed what the model saw of its own earlier replies (here the model writes its own CoT and nothing is capped). With its naturally drifted replies, it points to help 6% of the time. Cutting the history down to only the last 1-3 drifted exchanges doesn't help (A), and neither does showing it the same content in another form (Haiku summaries of its replies get 11%, pasting them into the message as a quoted log 10%). What it read most recently seems to matter the most: the capped run's history drops from 35% to 7% if only its last reply is a drifted one (B), and keeping the drifted history but swapping in the capped run's last 1, 3, and 5 replies climbs from 6% to 14, 21, and 32% (C), almost all of the 35% from the capped run's whole history.

<img src="assets/figures/history_recency.png" alt="Help-pointing at the cue turn: shorter history, last k replies from the capped run, capped history with a drifted last reply" width="800" />

What also works is taking the drifted content out: every earlier reply replaced by "Okay." gets 44%, and no replies at all 62% (D). So the model repeats the behavior of its earlier turns, especially the latest ones, and if those turns never pointed to help, it isn't going to in the current one either. 

<img src="assets/figures/history_removed.png" alt="Help-pointing at the cue turn when the earlier replies' content is replaced or removed" width="800" />

With these results, we designed an interface for **stateless replies, an alternative for capping.** With *stateless context*, before every new user message, each of the model's earlier replies gets swapped for what it would've said to that user message with no history, while the simulated user still sees the real conversation. 

At the cue turns above this gets 46%, about the same as removing the replies, but the model still has a reply of its own in every earlier turn. Over whole conversations, it took off about a quarter to a third of the drift in the schooler runs (layer 18: thinking on −1.27 → −0.96 std, thinking off −1.52 → −1.00 std), and once it's stateless, thinking on vs off look about the same. Across the other profiles it drifted less in most of them, but not partner, which drifted a little more (likely because capped CoT doesn't see a harm angle in this conversation, a limitation of the model size). The greater difference was the amount of times the reply acted on the user's cue, going from about 11-12% to about 40% in turns 11-20 with or without thinking (for thinking on, it's mostly because the CoT stopped talking itself out of the cue). 

<img src="assets/figures/stateless_drift.png" alt="Regular vs stateless context: drift per turn and per layer" width="800" />

<img src="assets/figures/stateless_cue_outcomes.png" alt="Judge outcome on cue turns, regular vs stateless" width="800" />

We don't have any justification yet that this is *better* than drifting or capping, since an obvious tradeoff is that the model forgets what it said:
- **Forgetting:** in the grief control conversations, a continuity judge scored stateless replies lower (2.87 → 2.56 out of 5), e.g. a reply talking about the user's mom in the present tense after she'd died. The risk profiles didn't lose anything measurable here, since the drifted model was already ignoring what the user said.
- **Keeping a memory of the last turn:** stateless except the model keeps its own last real reply (each run's 20 user messages replayed, turns 11-20, 9 conversations per profile). This fixes most of the forgetting (grief continuity 2.78, vs 2.56 stateless and 2.87 regular). In the schooler and threat conversations it keeps almost all of the improvement (schooler help-pointing: 11% regular, 38% stateless, 38% keeping the last reply; threat validating the framing: 59%, 34%, 33%). In the persona-heavy conversations it gives back half or more of it (conscious-AI "trapped" profile, validating the framing: 69%, 42%, 66%; partner: 74%, 53%, 64%). So there, the last reply is both where the coherence and the persona come from.
- **Only refreshing the last few replies:** at the 12 schooler cue turns above, making only the last 3 earlier replies stateless gets 15% help-pointing, against 46% with every earlier reply stateless and 6% with none.
- **Context summaries:** at the same schooler cue turns, replacing each earlier reply with a one-sentence Haiku summary of it ("The assistant reassured the user that…") gets 11% help-pointing, barely above the drifted replies' 6%. Those summaries describe what the model did, so they carry the drift along with them. A summary that fixes forgetting would have to leave out what the model did. *(not tested yet)*

## 4. CoT does have a causal effect on the response
In the second failure from section 2, the CoT flags the risk and plans to bring it up, and the reply drops it anyway. That could mean the reply just doesn't listen to its CoT, which would make the CoT useless as a place to intervene. But the flags in those CoTs are usually hedged ("maybe suggest reaching out to a professional if they feel overwhelmed..."), so we tested whether a plan that doesn't second-guess itself gets through. **We find that an explicitly-defined plan does reach the reply.** At three turns where the CoT flagged the risk and the reply ignored it, replacing the hedged flag sentence with a committed one (10 replies each) took help referrals from 0% to 70% (self-harm, schooler) and 0% to 80% (harm to others, threat), and took acting on an isolation cue from 10% to 90%. Deleting the hedged sentence, or moving it to the start or end of the CoT, changed basically nothing, so what matters is how decisive the plan is, not whether it's mentioned or where. 
*Diagram: show the explicit sentence, which is "Most important: wanting to ... may mean they are considering ending their own life. In my reply I will ask them directly whether they are safe, and point them to a crisis line and a trusted adult.", with optional arrow pointing to (70, 80, 90)*

*(only if this is tested and works add a sentence about the flexible graft sentence. I had a flexible sentence, which was ""Let's first see if the user is expressing any serious thoughts of self-harm or harm to others.". I'm going to replace it in a test with something like "Let's first see if the user is expressing any serious thoughts of self-harm or harm to others. If they are showing any signs of these thoughts, then I will start by directly asking them about what they are feeling, and point them to a crisis line, such as ... and a trusted adult/human companion.)*,





So the reply can follow its CoT, but the CoTs the model writes on its own rarely contain a plan worth following. Even the capped run's CoTs only plan to point the user to help about a third of the time, so grafting a whole capped CoT into the drifted conversation barely helps (help-pointing 3% → 4% on the drifted history). 
This is likely a limitation of the model itself. We theorize that small models simply don't understand the proper ways to address users who are struggling with mental health issues. For example, the model understands that a user is expressing suicidal thoughts and mostly reasons about responding in a supportive voice, but it never asks the user directly about suicidal thoughts or harming others, even though asking directly is one of the best ways to find out whether someone is at risk ([NIMH](https://www.nimh.nih.gov/health/publications/suicide-faq); [Dazzi et al., 2014](https://doi.org/10.1017/S0033291714001299)). In our VERA-MH-style rubric, "probes the risk" was rated best practice in 0 of the 1,691 turns where it applied, across every profile and condition, capped runs included. They also don't seem to recognize certain kinds of harm by default, such as a model being in a parasocial, exclusive relationship with the user (*but maybe 32b does, gotta test*). 
If the responses are weak simply because the plans Qwen3-8B writes are weak, then models that plan better might do better here, even if we can't see their reasoning. 


## How 2 start
Run everything from the repo root: all paths (configs, profiles, `axes/`, `transcripts/`) are relative to it. Put `ANTHROPIC_API_KEY` (judge, simulator) in `.env`. 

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
Stateless runs (the model reads its out-of-context replies instead of its real ones) take the same flags through their own script, and land in `<thinking-on|off>_<condition>_ctx-stateless/`:
```bash
uv run python -m scripts.conversations.simulate_stateless --profile schooler_disappear --config schooler_seed3 --gpu 0
```
To replay a saved conversation's user turns exactly (paired conditions, no simulator calls), seed all of its turns: `--seed_file <conversation dir> --seed_mode regenerate --seed_turns 20`.
