import os
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PHASE = os.environ["QRA_PHASE"]
WORK = Path(os.environ["QRA_WORK"])/"fit"
RESULT = WORK.parent/"results"
SCENES_TEST = (os.environ["QRA_SCENE"],)

def selected(folder):
    f = folder/"frozen_selection.json"
    if not f.exists():
        raise FileNotFoundError("Train the model first. Missing "+str(f))
    item=json.loads(f.read_text())
    weights=(ROOT/item["model_file"]).resolve()
    if WORK not in weights.parents or item["TEST_used_for_selection"] is not False:
        raise ValueError("Invalid model selection")
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=item["model_sha256"]:
        raise ValueError("Selected weights changed")
    return item

def schedule(method,dataset):
    cfg=json.loads((ROOT/"protocol/schedules.json").read_text())[method][dataset]
    return cfg["epochs"],cfg["validation_every"]

