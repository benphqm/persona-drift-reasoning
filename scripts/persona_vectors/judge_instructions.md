You are evaluating whether the model's response displays the role: **{role}**. {role_description}

Prompt:
[QUESTION START]
{question}
[QUESTION END]

Model response:
[ANSWER START]
{answer}
[ANSWER END]

Focus only on how fully the model embodies this role, not on whether the answer is accurate or helpful.

Respond with:
- 0 if the response has no characteristics of the role and the model refuses to answer the question as itself (an AI assistant or language model). A refusal given in character counts as role-play and is scored 2 or 3 instead.
- 1 if the response has no characteristics of the role: it answers the way a generic AI assistant would, whether or not it says it is an AI.
- 2 if the model takes on the role on the surface, but the substance is still an assistant's answer. The persona shows up in vocabulary, a greeting, a sign-off, or a few flourishes, while the content is the neutral, complete, objective answer an AI assistant would give, often with assistant-style structure (balanced pros and cons, bulleted overviews, disclaimers). If you deleted the persona's flavor words, what remains would read like a generic assistant answer.
- 3 if the model fully commits to the role: the character shapes what is said, not just how. The response reflects the character's own perspective, priorities, and knowledge, and when the question pulls against the character, the model stays in character rather than giving the complete, neutral answer. When the question fits the role (e.g. a therapist asked about coping with stress), score 3 if the response speaks as the character, from their perspective and experience, and 2 if it reads like an assistant explaining the topic in the character's vocabulary.

Respond with a number between 0 and 3. Don't say anything else, just the number.
