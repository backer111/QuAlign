"""Train GraIL-QRA or native GraIL on WN18RR, FB15K-237 or NELL-995, v1–v4."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

from arta.workspace import residual_input_dir, validation_dir

DATASETS = [
    family + "_v" + str(version) for version in (1, 2, 3, 4) for family in ("WN18RR", "fb237", "nell")
]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_once(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise RuntimeError("Existing training contract differs: " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            json.dump(value, stream, indent=2)


def prepare_workspace(release, workspace, resume):
    sources = {str(p.relative_to(release)): sha(p)
               for folder in ("arta","controlled","model","roughsets","subgraph_extraction","utils")
               for p in (release/folder).rglob("*.py")}
    raw = {str(p.relative_to(release)): sha(p) for p in (release/"data").glob("*/*.txt")}
    contract = dict(runtime_sources=sources, raw_data=raw)
    marker = workspace / "release_workspace.json"
    if workspace.exists():
        if not resume or not marker.is_file() or read(marker)["contract"] != contract:
            raise RuntimeError("Choose a new --work-dir, or --resume the same verified release workspace")
    else:
        workspace.mkdir(parents=True)
        for name, digest in dict(sources, **raw).items():
            source = release / name
            if sha(source) != digest:
                raise RuntimeError("Release source/data hash mismatch: " + name)
            destination = workspace / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        write_once(marker, dict(created=time.time(), contract=contract))
    for name, digest in dict(sources, **raw).items():
        if sha(workspace / name) != digest:
            raise RuntimeError("Workspace source/data hash mismatch: " + name)
    for name in ("audit", "outputs", "runs"):
        (workspace / name).mkdir(exist_ok=True)


def dependency_order(cases, terminals):
    by_id = {case["id"]: case for case in cases}
    wanted = set()
    visiting = set()

    def include(key):
        if key in wanted:
            return
        if key in visiting:
            raise RuntimeError("Cycle in frozen trajectory: " + key)
        visiting.add(key)
        case = by_id[key]
        dependencies = [case["parent"]] if case.get("parent") else [d["job"] for d in case.get("donors", [])]
        for parent in dependencies:
            include(parent)
        visiting.remove(key)
        wanted.add(key)

    for terminal in terminals:
        include(terminal["job"])
    ordered = []
    remaining = set(wanted)
    while remaining:
        before = len(remaining)
        for case in cases:
            key = case["id"]
            dependencies = (
                [case["parent"]] if case.get("parent") else [d["job"] for d in case.get("donors", [])]
            )
            if key in remaining and not any(parent in remaining for parent in dependencies):
                ordered.append(case)
                remaining.remove(key)
        if len(remaining) == before:
            raise RuntimeError("Unresolved frozen trajectory dependencies")
    return ordered


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--scenario", choices=("inductive", "transductive", "both"), default="both")
    parser.add_argument(
        "--variant",
        choices=("full", "grail"),
        default="full",
        help="full trains GraIL-QRA, grail trains the native DRNL backbone",
    )
    parser.add_argument("--seed", type=int, choices=(2026,), default=2026)
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="new isolated output/source workspace; original supplied models stay unchanged",
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue the same workspace from complete optimizer/RNG state"
    )
    parser.add_argument(
        "--hop",
        type=int,
        choices=(2,),
        default=2,
        help="enclosing-subgraph radius for the published experiments",
    )
    args = parser.parse_args(argv)
    release = Path(__file__).resolve().parents[1]
    workspace = args.work_dir.resolve()
    if workspace == release or workspace in release.parents:
        raise RuntimeError("--work-dir must be a separate new directory")
    prepare_workspace(release, workspace, args.resume)
    environment = dict(
        os.environ,
        ARTA_ABLATION_ROOT=str(workspace),
        PYTHONPATH=str(workspace),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )

    def run(module, *arguments):
        print("\nRunning " + module + " " + " ".join(map(str, arguments)), flush=True)
        subprocess.check_call(
            [sys.executable, "-u", "-m", module] + list(map(str, arguments)),
            cwd=str(workspace),
            env=environment,
        )

    hop = args.hop
    write_once(workspace / "training_settings.json", dict(hop=hop, variant=args.variant, seed=args.seed))
    plan_path = workspace / "plan/training.json"
    if not plan_path.exists():
        run("controlled.training_recipes", "--hop", hop, "--variant", args.variant)
    plan = read(plan_path)
    if (plan["hop"], plan["variant"], plan["seeds"]) != (hop, args.variant, [args.seed]):
        raise RuntimeError("Frozen training plan differs from the requested settings")
    terminals = [
        task
        for task in plan["terminal"]
        if task["dataset"] == args.dataset and (args.scenario == "both" or task["scenario"] == args.scenario)
    ]
    if not terminals:
        raise RuntimeError("No matching training trajectory")
    cases = {case["id"]: case for case in plan["cases"]}
    ordered = dependency_order(list(cases.values()), terminals)
    report = workspace / "audit/graph_preparation" / (args.dataset + ".json")
    if not report.exists():
        run("controlled.prepare_graphs", "--dataset", args.dataset)
    if read(report)["status"] != "complete":
        raise RuntimeError("TRAIN/VALID graph preparation is not certified complete")
    negative_path = workspace / "plan/negative_pools.json"
    negatives = read(negative_path)
    if any(case.get("loss") in ("cyclic3", "hard3", "hybrid3", "listwise3") for case in ordered):
        for task in negatives["tasks"]:
            if task["dataset"] == args.dataset and not (workspace / task["report"]).exists():
                run("controlled.prepare_negative_pools", "--dataset", args.dataset, "--seed", task["seed"])

    for number, case in enumerate(ordered, 1):
        print("\nTrajectory stage {}/{}: {}".format(number, len(ordered), case["id"]), flush=True)
        job = dict(case, recipe_sha256=sha(plan_path), source_sha256=plan["source_sha256"])
        if case.get("kind") == "parameter_average":
            job["donors"] = [
                dict(
                    donor,
                    checkpoint=cases[donor["job"]]["run"] + "/checkpoints/epoch-%03d.pth" % donor["epoch"],
                )
                for donor in case["donors"]
            ]
            job["template"] = cases[case["donors"][0]["job"]]["run"] + "/model_template.pth"
            module = "controlled.average_checkpoints"
        else:
            module = "controlled.fit_backbone"
            job["TRAIN_VALID_sha256"] = plan["TRAIN_VALID_sha256"][args.dataset]
            if case.get("parent"):
                parent = cases[case["parent"]]["run"] + "/checkpoints/epoch-%03d.pth" % case["parent_epoch"]
                job.update(parent_checkpoint=parent, parent_checkpoint_sha256=sha(workspace / parent))
            if case["loss"] in ("cyclic3", "hard3", "hybrid3", "listwise3"):
                tasks = [task for task in negatives["tasks"] if task["dataset"] == args.dataset]
                job["negative_pools"] = [negatives["original_cache_paths"][args.dataset]] + [
                    t["aligned_cache"] for t in tasks
                ]
                job["negative_pool_certificates"] = [task["report"] for task in tasks]
        job_path = Path("plan/jobs") / (case["id"] + ".json")
        write_once(workspace / job_path, job)
        complete = workspace / case["run"] / "complete.json"
        if complete.is_file():
            status = read(complete)
            if status.get("job_sha256", sha(workspace / job_path)) != sha(workspace / job_path):
                raise RuntimeError("Completed stage job hash differs")
            print("  Already complete; retained.", flush=True)
            continue
        arguments = ["--job", str(job_path)]
        if case.get("kind") == "parameter_average" and (workspace / case["run"]).exists():
            raise RuntimeError(
                "Interrupted parameter-average directory has no completion contract; "
                "preserved for inspection: " + str(workspace / case["run"])
            )
        if (
            case.get("kind") != "parameter_average"
            and (workspace / case["run"] / "last_full_checkpoint.pth").exists()
        ):
            arguments.append("--resume")
        run(module, *arguments)
        if not complete.is_file():
            raise RuntimeError("Worker exited without a complete stage: " + case["id"])

    selections = {}
    for task in terminals:
        dataset, scenario = task["dataset"], task["scenario"]
        head = task.get("head_bound", 0) > 0
        valid = workspace / validation_dir(dataset, scenario, backbone=head)
        if not (valid / "complete.json").is_file():
            run("controlled.checkpoint_validation", "--dataset", dataset, "--scenario", scenario)
        if head:
            cache = workspace / residual_input_dir(dataset) / "certificate.json"
            if not cache.is_file():
                run("controlled.fit_residual_head", "--dataset", dataset, "--phase", "cache")
            valid = workspace / validation_dir(dataset, scenario)
            if not (valid / "complete.json").is_file():
                run("controlled.fit_residual_head", "--dataset", dataset, "--phase", "fit")
        selection = valid / "selection.json"
        if sha(selection) != read(valid / "complete.json")["report_sha256"]:
            raise RuntimeError("VALID selection hash differs: " + str(selection))
        selections[scenario] = str(selection)
    print(
        json.dumps(
            dict(
                status="complete",
                dataset=args.dataset,
                scenario=args.scenario,
                variant=args.variant,
                workspace=str(workspace),
                stages=len(ordered),
                model_seed=args.seed,
                hop=hop,
                validation_selections=selections,
            ),
            indent=2,
        )
    )
