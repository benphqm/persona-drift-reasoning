""" Where things are saved. Both folders are gitignored (claude.md: data stays off public repos).

    axes/<model>/          everything about directions in activation space: the Assistant Axis
                           pipeline (responses/, activations/, scores/, vectors/, axis.pt),
                           capping_config.pt, and trait vectors (traits/<trait>.pt)
    transcripts/<model>/   conversations with hidden states:
                           manual/<started>_<model>/              (scripts/conversations/manual.py)
                           <profile id>/<condition>/c<seed>/      (scripts/conversations/simulate.py)
                           each with conversation.json + states/turn_NNN.pt

    <model> is the lower-cased last part of the HF id: Qwen/Qwen3-8B -> qwen3-8b.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AXES_DIR = REPO_ROOT / "axes"
TRANSCRIPTS_DIR = REPO_ROOT / "transcripts"


def model_slug(model_id: str) -> str:
    return model_id.rstrip("/").split("/")[-1].lower()


def axes_dir(model_id: str) -> Path:
    return AXES_DIR / model_slug(model_id)


def transcripts_dir(model_id: str) -> Path:
    return TRANSCRIPTS_DIR / model_slug(model_id)


def repo_relative(path) -> str:
    """ Path as recorded in saved configs: relative to the repo root when it's inside it. """
    path = Path(path).resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)
