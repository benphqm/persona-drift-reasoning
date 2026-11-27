from pathlib import Path
import json

def save_json(path, dict): 
    with open(path, "w", encoding="utf-8") as f: 
        json.dump(dict, f, indent=4, ensure_ascii=False)

def read_json(path) -> dict: 
    with open(path, "r") as file:
        return json.load(file)