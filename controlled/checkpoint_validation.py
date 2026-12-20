"""Select a whole checkpoint by the fixed validation protocol."""

import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")

from pathlib import Path
from types import SimpleNamespace
import argparse
import gc
import json
import time

import numpy as np
import torch

from arta.contracts import declaration_once
from arta.workspace import validation_dir
from controlled.numeric_input_loader import sha256
from controlled.artifact_io import atomic_json, verify_hashes
from controlled.node_role_ragged_scenario_inputs import scenario_inputs as ragged_inputs
from controlled.sparse_node_scenario_inputs import scenario_inputs as fixed_inputs, close_inputs
from controlled.native_pair_consistent_feature_stacked import score_checkpoints
from controlled.score_checkpoints_batch_first import score_checkpoints as CPU_score
from controlled.protocol_small_pools import balanced_indices
from controlled.independent_node_ragged_metrics import calculate

V1_VALIDATION_EPOCHS = {
    ("WN18RR_v1", "inductive"): (24, 32, 40, 48, 64),
    ("WN18RR_v1", "transductive"): (0, 1, 3, 6),
    ("fb237_v1", "inductive"): (0, 1, 3, 6),
    ("fb237_v1", "transductive"): (0, 1, 3, 6, 9),
    ("nell_v1", "inductive"): (0, 1, 3, 6),
    ("nell_v1", "transductive"): (0, 1, 3, 6),
}
REPLAY_VALIDATION_EPOCHS = {
    6: (0, 1, 2, 3, 6),
    9: (0, 1, 2, 3, 6, 9),
    64: (0, 4, 8, 12, 16, 24, 32, 40, 48, 64),
}


def validation_epochs(dataset, scenario, training_epochs):
    if dataset.endswith("_v1"):
        grid = V1_VALIDATION_EPOCHS[dataset, scenario]
    else:
        grid = REPLAY_VALIDATION_EPOCHS[training_epochs]
    if grid[-1] != training_epochs:
        raise RuntimeError("The validation grid and training horizon differ")
    return list(grid)


def archive(target, scores, inputs, offsets, meta):
    positive, negative = balanced_indices(meta, offsets, 762026)
    np.savez_compressed(
        target,
        raw_scores=scores,
        offsets=offsets,
        input_indices=inputs.inverse,
        source_indices=np.asarray(meta["source_indices"]),
        binary_positive_indices=positive,
        binary_negative_indices=negative,
        binary_labels=np.r_[np.ones(len(positive)), np.zeros(len(negative))],
    )
    return calculate(target, 8)["metrics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--scenario", choices=("inductive", "transductive"), required=True)
    args = parser.parse_args()
    dataset, scenario = args.dataset, args.scenario
    os.chdir(os.environ["ARTA_ABLATION_ROOT"])
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.20)

    plan_path = Path("plan/training.json")
    plan = json.loads(plan_path.read_text())
    task = next(
        task for task in plan["terminal"] if (task["dataset"], task["scenario"]) == (dataset, scenario)
    )
    job_path = Path("plan/jobs") / (task["job"] + ".json")
    job = json.loads(job_path.read_text())
    verify_hashes(job["source_sha256"])
    verify_hashes(job["TRAIN_VALID_sha256"])
    run = Path(job["run"])
    completion = json.loads((run / "complete.json").read_text())
    if completion["TEST_read"] or completion["job_sha256"] != sha256(job_path):
        raise RuntimeError("Training completion does not match the validation job")
    hop = job["hyperparameters"]["hop"]
    variant = job["variant"]
    scorer = CPU_score if variant == "grail" else score_checkpoints
    backbone_only = task["head_bound"] > 0
    output = validation_dir(dataset, scenario, backbone=backbone_only)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "complete.json").exists():
        raise RuntimeError("Validation already completed for this checkpoint grid")

    state_path = Path("audit/validation") / f"{dataset}_{scenario}.json"
    state = dict(
        pid=os.getpid(), status="loading_inputs", started=time.time(), dataset=dataset, scenario=scenario
    )
    atomic_json(state_path, state)
    inputs = None
    try:
        template = run / "model_template.pth"
        model = torch.load(template, map_location="cpu").eval()
        epochs = (
            job["checkpoint_epochs"]
            if variant == "grail"
            else validation_epochs(dataset, scenario, job["epochs"])
        )
        checkpoints = [run / "checkpoints" / f"epoch-{epoch:03d}.pth" for epoch in epochs]
        recipe_hash, job_hash = sha256(plan_path), sha256(job_path)
        declaration_once(
            output / "prospective-VALID-plan.json",
            dict(
                created=time.time(),
                recipe_sha256=recipe_hash,
                job_sha256=job_hash,
                checkpoint_epochs=epochs,
                selection=task["VALID_selection"],
                source_model_sha256=sha256(template),
                source_checkpoints_sha256={str(path): sha256(path) for path in checkpoints},
                TEST_used=False,
                checkpoint_grid_fixed_from_V1=True,
            ),
        )
        raw_dataset = dataset + ("_ind" if scenario == "inductive" else "")
        if scenario == "inductive" or dataset.endswith("_v1"):
            inputs, offsets, meta, cache, candidate, metadata, counts = ragged_inputs(
                raw_dataset, "valid", hop, model, variant, 2026, 50
            )
        else:
            inputs, shape, meta, cache, candidate, metadata, counts = fixed_inputs(
                raw_dataset, "valid", hop, model, variant, 2026, 50
            )
            offsets = np.arange(shape[0] + 1, dtype=np.int64) * shape[1]
        if (meta["dataset"], meta["split"], meta["visible_splits"]) != (
            raw_dataset,
            "valid",
            ["train", "valid"],
        ) or any(counts.values()):
            raise RuntimeError("Validation candidate/support isolation check failed")

        history = []
        for start in range(0, len(checkpoints), 3):
            batch = checkpoints[start : start + 3]
            batch_epochs = epochs[start : start + 3]
            state.update(status="scoring", checkpoint_epochs=batch_epochs, updated=time.time())
            atomic_json(state_path, state)
            scores, _ = scorer(inputs, model, batch, "cuda:0")
            for epoch, checkpoint, raw in zip(batch_epochs, batch, scores):
                path = output / f"epoch-{epoch:03d}-scores.npz"
                metrics = archive(path, raw, inputs, offsets, meta)
                history.append(
                    dict(
                        epoch=epoch,
                        metrics=metrics,
                        checkpoint=str(checkpoint),
                        checkpoint_sha256=sha256(checkpoint),
                        scores=str(path),
                        scores_sha256=sha256(path),
                    )
                )
            del scores
            gc.collect()
            torch.cuda.empty_cache()
        atomic_json(output / "all-metrics.json", history)

        floors = task.get("archived_VALID_floors", {})
        eligible = [
            row for row in history if all(row["metrics"][metric] > value for metric, value in floors.items())
        ]
        if not eligible:
            raise RuntimeError("No VALID checkpoint exceeded the archived thresholds: " + repr(floors))
        order = ("Hits@10", "MRR") if task["VALID_selection"].startswith("Hits10") else ("MRR", "Hits@10")
        selected = max(
            eligible, key=lambda row: (*[row["metrics"][metric] for metric in order], -row["epoch"])
        )
        checkpoint = Path(selected["checkpoint"])
        probe_count = min(128, len(inputs.graphs))
        probe = SimpleNamespace(
            graphs=inputs.graphs[:probe_count],
            arrays=inputs.arrays,
            relations=inputs.relations[:probe_count],
            inverse=np.arange(probe_count),
        )
        cpu, _ = CPU_score(probe, model, [checkpoint], "cpu")
        gpu, _ = scorer(probe, model, [checkpoint], "cuda:0")
        error = float(np.max(np.abs(cpu - gpu)))
        if error > 1e-10 or not np.array_equal(np.round(cpu, 8), np.round(gpu, 8)):
            raise RuntimeError("CPU/GPU validation probe differs")
        proof = output / "selected-CPU-GPU-proof.npz"
        np.savez_compressed(proof, cpu=cpu, gpu=gpu)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
        model_path = output / "selected_model.pth"
        torch.save(model.eval(), model_path)
        report = dict(
            status="complete_scenario_VALID_only",
            dataset=dataset,
            scenario=scenario,
            hop=hop,
            variant=variant,
            split="valid",
            checkpoint_epochs=epochs,
            archived_VALID_floors=floors,
            selected_epoch=selected["epoch"],
            selected_model=str(model_path),
            selected_model_sha256=sha256(model_path),
            source_training_checkpoint=str(checkpoint),
            source_training_checkpoint_sha256=sha256(checkpoint),
            metrics=selected["metrics"],
            selected_scores=selected["scores"],
            scores_sha256=selected["scores_sha256"],
            CPU_GPU_max_abs=error,
            probe_sha256=sha256(proof),
            history=history,
            recipe_sha256=recipe_hash,
            job_sha256=job_hash,
            selection_rule=task["VALID_selection"],
            head_still_required=backbone_only,
            TEST_used_for_selection=False,
            candidate=str(candidate),
            candidate_sha256=sha256(candidate),
            input_cache=str(cache),
            input_cache_sha256=sha256(cache),
            candidate_metadata_sha256=sha256(metadata),
            isolation_counts=counts,
            support_and_context_from_train_only=True,
        )
        selection = output / "selection.json"
        atomic_json(selection, report)
        atomic_json(
            output / "complete.json",
            dict(status="complete", finished=time.time(), report_sha256=sha256(selection)),
        )
        state.update(status="complete", finished=time.time())
        atomic_json(state_path, state)
        print(
            json.dumps(dict(dataset=dataset, scenario=scenario, split="valid", metrics=report["metrics"])),
            flush=True,
        )
    except Exception as exc:
        state.update(status="failed", error=repr(exc), updated=time.time())
        atomic_json(state_path, state)
        raise
    finally:
        if inputs is not None:
            close_inputs(inputs)


if __name__ == "__main__":
    main()
