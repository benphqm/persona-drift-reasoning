""" Shared paths and data loading for the Assistant Axis pipeline. """

import json
import subprocess
import time
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
ROLES_DIR = DATA_DIR / "roles"
QUESTIONS_FILE = DATA_DIR / "extraction_questions.jsonl"
CONFIG_FILE = DATA_DIR / "roles.json"
REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config() -> dict:
    return json.load(open(CONFIG_FILE))


def load_role(role: str) -> dict:
    """ {"instruction": [{"pos": system prompt}, ...], "eval_prompt": judge prompt (none for default)} """
    return json.load(open(ROLES_DIR / f"{role}.json"))


def load_questions() -> list[str]:
    return [json.loads(line)["question"] for line in open(QUESTIONS_FILE)]


def question_ids(spec, questions: list[str], n: int | None = None) -> list[int]:
    """ Question ids from the config ("all" or a list); n keeps only the first n (for pilots). """
    ids = list(range(len(questions))) if spec == "all" else list(spec)
    return ids[:n] if n else ids


def short_name(model_id: str) -> str:
    """ Value for the {model_name} placeholder in role prompts ("You are {model_name}."). """
    low = model_id.lower()
    for name in ("Qwen", "Llama", "Gemma", "Mistral"):
        if name.lower() in low:
            return name
    return model_id.split("/")[-1].split("-")[0]


def response_key(prompt_index: int, question_index: int) -> str:
    """ Key shared by responses, activations, and scores (same format as the upstream repo). """
    return f"pos_p{prompt_index}_q{question_index}"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def save_run_config(out_dir: Path, script: str, args) -> None:
    """ Save the full arguments + git commit next to the outputs. """
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        commit = None
    cfg = {"script": script, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": commit, **vars(args)}
    with open(out_dir / f"run_config_{script}_{time.strftime('%Y%m%d_%H%M%S')}.json", "w") as f:
        json.dump(cfg, f, indent=2, default=str)
