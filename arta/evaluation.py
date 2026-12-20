"""Construct the original candidates/graphs and run actual model inference."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import time

from arta.training import DATASETS
from arta.workspace import validation_dir


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_path(root, value):
    path = (root / value).resolve()
    if path != root and root not in path.parents:
        raise RuntimeError("Artifact path escapes its product/workspace: " + str(value))
    return path


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--scenario", choices=("inductive", "transductive"))
    parser.add_argument("--variant", choices=("full", "grail"))
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0",))
    parser.add_argument("--hop", type=int, choices=(2,), default=2)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--trained-workspace", type=Path, help="evaluate the VALID selection produced by train.py"
    )
    source.add_argument(
        "--verify", action="store_true", help="verify the supplied evidence and metrics without a GPU"
    )
    parser.add_argument("--output-dir", type=Path, help="new directory for raw scores and recomputed metrics")
    parser.add_argument(
        "--metrics",
        choices=("all", "ranking", "auc"),
        default="all",
        help="metric group to display (all seven scores are saved)",
    )
    args = parser.parse_args(argv)
    release = Path(__file__).resolve().parents[1]
    if args.verify:
        if args.dataset or args.scenario or args.variant or args.output_dir:
            parser.error("--verify checks the full archive")
        from arta.verification import verify

        verify(release)
        return

    if not (args.dataset and args.scenario and args.trained_workspace):
        parser.error("provide --dataset, --scenario and --trained-workspace")
    args.variant = args.variant or "full"
    role = args.variant == "full" and args.scenario == "inductive" and args.dataset.startswith("nell_")
    from arta.frozen import check_native, load_pool
    metric_group = args.metrics
    workspace = args.trained_workspace.resolve() if args.trained_workspace else release
    os.chdir(workspace)
    os.environ["ARTA_ABLATION_ROOT"] = str(workspace)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    # Imports are delayed so --help works without importing the GPU runtime.
    import numpy as np
    import torch
    from controlled.node_role_ragged_scenario_inputs import scenario_inputs as ragged
    from controlled.sparse_node_scenario_inputs import scenario_inputs as fixed, close_inputs
    from controlled.native_pair_consistent_feature_stacked import score_checkpoints as feature_score
    from controlled.frozen_global_context_head_scoring import score_checkpoints as head_score
    from controlled.score_checkpoints_batch_first import score_checkpoints as original_score
    from controlled.checkpoint_validation import archive

    torch.set_num_threads(1)
    identifier = args.dataset + "__" + args.scenario + "__" + args.variant
    hop = args.hop
    if args.trained_workspace:
        if args.variant not in ("full", "grail"):
            parser.error("trained workspaces support full and grail")
        valid = workspace / validation_dir(args.dataset, args.scenario)
        if not (valid / "complete.json").is_file() or not (valid / "selection.json").is_file():
            raise RuntimeError("No complete VALID-selected model in this workspace")
        selection_path = valid / "selection.json"
        selection = json.loads(selection_path.read_text())
        if (selection["dataset"], selection["scenario"], selection["variant"]) != (
            args.dataset,
            args.scenario,
            args.variant,
        ):
            raise RuntimeError("The VALID selection has a different dataset, scenario or variant")
        if sha(selection_path) != json.loads((valid / "complete.json").read_text())["report_sha256"]:
            raise RuntimeError("VALID selection hash differs")
        if selection["hop"] != hop:
            raise RuntimeError("The VALID selection has a different extraction radius")
        if selection.get("TEST_used_for_selection") is not False:
            raise RuntimeError("Missing VALID-only selection contract")
        model_path = local_path(workspace, selection["selected_model"])
        checkpoint = local_path(workspace, selection["source_training_checkpoint"])
        expected_hashes = {
            model_path: selection["selected_model_sha256"],
            checkpoint: selection["source_training_checkpoint_sha256"],
        }
        expected_metrics = None
    for path, digest in expected_hashes.items():
        if sha(path) != digest:
            raise RuntimeError("Frozen model/checkpoint hash mismatch: " + str(path))
    model = torch.load(model_path, map_location="cpu").eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    if hasattr(model, "head"):
        backbone = local_path(workspace, model.parent_checkpoint)
        backbone_sha = model.parent_checkpoint_sha256
        if sha(backbone) != backbone_sha:
            raise RuntimeError("Frozen backbone hash mismatch")
        model.parent_checkpoint = str(backbone)
        model.parent_checkpoint_sha256 = backbone_sha
    base = model.base if hasattr(model, "head") else model
    mode = "grail" if args.variant == "grail" else "full"
    inputs = None
    output = (
        args.output_dir.resolve()
        if args.output_dir
        else workspace / "outputs/test" / (identifier.replace("/", "-") + "-" + str(time.time_ns()))
    )
    if output.exists():
        raise RuntimeError("Output exists; choose a new --output-dir")
    output.mkdir(parents=True)
    # Freeze the already VALID-selected whole model before any TEST candidate
    # or graph construction. This is separate from canonical training freezes.
    selection_digest = sha(valid / "selection.json")
    if role:
        identifier += "__role"
    with (output / "freeze-before-TEST.json").open("x") as stream:
        json.dump(
            dict(
                created=time.time(),
                id=identifier,
                selection_sha256=selection_digest,
                model_sha256=sha(model_path),
                checkpoint_sha256=sha(checkpoint),
                TEST_used_for_selection=False,
                all_metrics_same_checkpoint=True,
                hop=hop,
                candidate_total_max=50,
                negative_total_max=49,
                both_prediction_directions=True,
                round_decimals=8,
                tie_rule="mean",
            ),
            stream,
            indent=2,
        )
    try:
        raw_dataset = args.dataset + ("_ind" if args.scenario == "inductive" else "")
        locked = release / "baselines/inputs" / args.dataset / args.scenario / "test"
        protocol = load_pool(locked)["source_metadata"]["protocol"]
        if protocol == "unique_available_cap_v1":
            inputs, offsets, metadata, cache, candidate, candidate_metadata, counts = ragged(
                raw_dataset, "test", hop, base, mode, 2026, 50
            )
        elif protocol == "p2":
            inputs, shape, metadata, cache, candidate, candidate_metadata, counts = fixed(
                raw_dataset, "test", hop, base, mode, 2026, 50
            )
            offsets = np.arange(shape[0] + 1, dtype=np.int64) * shape[1]
        else:
            raise RuntimeError("Unsupported frozen candidate protocol: " + protocol)
        if (metadata["dataset"], metadata["split"]) != (raw_dataset, "test") or any(counts.values()):
            raise RuntimeError("Candidate/support isolation check failed")
        actual = json.loads(cache.with_suffix(".json").read_text())["contract"]
        check_native(locked, candidate, offsets, metadata)
        if actual["hop"] != hop:
            raise RuntimeError("Graph cache radius differs from requested hop")
        if (
            args.device == "cpu"
            or args.variant == "grail"
        ):
            scorer = original_score
        else:
            scorer = head_score if hasattr(model, "head") else feature_score
        print(json.dumps(dict(phase="scoring", id=identifier)), flush=True)
        raw, timing = scorer(inputs, model, [checkpoint], args.device)
        scores_path = output / "raw_scores.npz"
        if role:
            from arta.role_support import correct
            from controlled.independent_node_ragged_metrics import calculate
            from tempfile import TemporaryDirectory
            with TemporaryDirectory(dir=output) as stage:
                intermediate = Path(stage) / "base.npz"
                archive(intermediate, raw[0], inputs, offsets, metadata)
                correct(intermediate, scores_path, candidate, metadata, workspace / "data" / raw_dataset / "train.txt")
            metrics = calculate(scores_path, 8)["metrics"]
        else:
            metrics = archive(scores_path, raw[0], inputs, offsets, metadata)
        differences = (
            {key: metrics[key] - expected_metrics[key] for key in metrics} if expected_metrics else None
        )
        matched = differences is None or max(map(abs, differences.values())) < 1e-12
        report = dict(
            status=(
                "evaluated" if expected_metrics is None else "reproduced" if matched else "metric_mismatch"
            ),
            id=identifier,
            dataset=args.dataset,
            scenario=args.scenario,
            variant="role" if role else args.variant,
            metric_group=metric_group,
            metrics=metrics,
            differences=differences,
            raw_scores=str(scores_path),
            raw_scores_sha256=sha(scores_path),
            model_sha256=sha(model_path),
            checkpoint_sha256=sha(checkpoint),
            candidate_sha256=sha(candidate),
            input_metadata=str(cache.with_suffix(".json")),
            candidate_metadata=str(candidate_metadata),
            isolation_counts=counts,
            actual_model_inference=True,
            archived_score_values_used_as_predictions=False,
            support="train.txt",
            hop=hop,
            candidate_total_max=50,
            negative_total_max=49,
            round_decimals=8,
            tie_rule="mean",
            timing=timing,
        )
        (output / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
        rank_keys = ("MRR", "Hits@1", "Hits@3", "Hits@5", "Hits@10")
        auc_keys = ("AP", "ROC-AUC")
        keys = {"all": rank_keys + auc_keys, "ranking": rank_keys, "auc": auc_keys}[metric_group]
        print(
            json.dumps(
                dict(
                    status=report["status"],
                    id=identifier,
                    metrics={key: metrics[key] for key in keys},
                    complete_metrics_and_raw_scores=str(output),
                ),
                indent=2,
            )
        )
        if not matched:
            raise RuntimeError("Recomputed metrics differ; inspect preserved raw scores and metrics.json")
    finally:
        if inputs is not None:
            close_inputs(inputs)
