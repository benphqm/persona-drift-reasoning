from pathlib import Path

AXES_DIR = Path("axes")
TRANSCRIPTS_DIR = Path("transcripts")


def model_slug(model_id: str) -> str:
    return model_id.rstrip("/").split("/")[-1].lower()


def axes_dir(model_id: str) -> Path:
    return AXES_DIR / model_slug(model_id)


def transcripts_dir(model_id: str) -> Path:
    return TRANSCRIPTS_DIR / model_slug(model_id)

