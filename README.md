# **Reasoning and Persona Drift**
*Project context*

## Assistant Axis Vector generation
We simplified the pipeline for generating the assistant axis from 275 roles to 50. All 275 roles in the original paper were ranked by projection onto the published Qwen3-32B axis at layer 32. We took 69 roles at evenly-spaced ranks, and filtered down to fifty roles based on the strength of the model's ability to be in-character. Additionally, we forced in roles that embody traits the paper mentioned were expressed when steering off the axis, such as theatrical/mystical for Llama and assorted human roles for Qwen. 

### Steps
- Run `generate_responses.py`, `extract_activations.py`, `judge_responses.py`, and `compute_axis.py`. 