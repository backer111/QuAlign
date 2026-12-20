"""Replay the V1-fixed parameter average, never a TEST-selected mixture."""

from pathlib import Path
import argparse, copy, json, os, time
import torch
from controlled.numeric_input_loader import sha256
from controlled.artifact_io import atomic_json, verify_hashes


def main():
    os.chdir(os.environ["ARTA_ABLATION_ROOT"])
    a = argparse.ArgumentParser()
    a.add_argument("--job", required=True)
    a = a.parse_args()
    j = json.loads(Path(a.job).read_text())
    verify_hashes(j["source_sha256"])
    assert j["kind"] == "parameter_average"
    weights = [torch.load(d["checkpoint"], map_location="cpu") for d in j["donors"]]
    coeff = [d["coefficient"] for d in j["donors"]]
    assert abs(sum(coeff) - 1) < 1e-12 and len({tuple(w) for w in weights}) == 1
    state = {}
    for k in weights[0]:
        if weights[0][k].is_floating_point():
            state[k] = sum(c * w[k] for c, w in zip(coeff, weights))
        else:
            assert all(torch.equal(w[k], weights[0][k]) for w in weights)
            state[k] = weights[0][k].clone()
    out = Path(j["run"])
    out.mkdir()
    (out / "checkpoints").mkdir()
    cp = out / "checkpoints/epoch-000.pth"
    torch.save(state, cp)
    model = torch.load(j["template"], map_location="cpu")
    model.load_state_dict(state)
    torch.save(model, out / "model_template.pth")
    atomic_json(out / "config.json", dict(job=j, job_sha256=sha256(a.job), TEST_read=False))
    atomic_json(
        out / "complete.json",
        dict(
            status="complete",
            created=time.time(),
            checkpoint_sha256=sha256(cp),
            TEST_read=False,
            new_optimization=False,
        ),
    )


if __name__ == "__main__":
    main()
