"""Required runtime helpers extracted verbatim from the frozen source; see evidence manifest."""
from pathlib import Path
import json
from controlled.protocol import sha256

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)

def verify_hashes(hashes):
    for path, expected in hashes.items():
        if sha256(path) != expected:
            raise ValueError('Frozen evaluation artifact changed: ' + path)
