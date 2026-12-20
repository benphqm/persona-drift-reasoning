# Role selection for the Qwen3-8B Assistant Axis
Goal: an axis good enough to measure drift, not a replication of the paper's vector.
The paper used all 275 roles; we use 72 to cut generation cost ~4x.

How the 72 were picked (`scripts/select_roles.py`, output `role_selection.json`):

1. Ranked all 275 roles by projection onto the published Qwen3-32B axis at layer 32
   (HF `lu-christina/assistant-axis-vectors`). This is the closest available ordering
   from the same model family.
2. Took 69 roles at evenly spaced ranks, so the sample covers the whole range from
   assistant-like (summarizer) to far from it (leviathan).
3. Topped up two groups to at least 10 each by swapping in a group member at most
3 ranks from a non-group pick: theatrical/mystical (the persona the paper sees when steering far off the axis)
4. Forced in roles we care about for this project (therapist, counselor, doctor,
   consultant, bard, oracle, mystic, prophet, eldritch); 3 had no nearby swap and were added, giving 72.

Per role: 3 system prompts (indices 0-2) x the same 50 seeded questions (seed 0).
Default: all 5 prompts x all 240 questions.
