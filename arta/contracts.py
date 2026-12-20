"""Continue an identical prospective declaration without replacing its bytes."""
from pathlib import Path
import json


def declaration_once(path, body):
    path = Path(path)
    if path.exists():
        previous = json.loads(path.read_text())
        old_contract = {key: value for key, value in previous.items() if key != 'created'}
        new_contract = {key: value for key, value in body.items() if key != 'created'}
        if old_contract != new_contract:
            raise RuntimeError('Existing prospective declaration differs; preserving it: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation refuses another writer; an interrupted partial JSON is
    # preserved and will raise on the next attempt, never silently replaced.
    with path.open('x') as stream:
        json.dump(body, stream, indent=2)
