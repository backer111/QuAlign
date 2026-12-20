"""Unified CLI. Import one selected backend only."""
import argparse
import importlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
GRAPH = {
    "SNRI": ("snri_hop3", "SNRIRecipe"),
    "ConGLR": ("conglr_adapter", "ConGLRRecipe"),
    "LogCo": ("logco_hop3", "LogCoHop3"),
    "REPORT": ("report_adapter", "ReportRecipe"),
    "REST": ("rest_adapter", "REST"),
    "S2DN": ("s2dn_adapter", "S2DN"),
}
MODELS = ["QuAlign", "QRA", "GraIL", *GRAPH, "SiaILP", "MoKGR", "HiMod", "ILP-SAGE"]


def main(phase):
    from arta.training import DATASETS
    p = argparse.ArgumentParser(description="Train or evaluate one model with locked ranking candidates.")
    p.add_argument("--model", choices=MODELS, default="QuAlign")
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--scenario", choices=["inductive","transductive","both"], default="both" if phase=="train" else "inductive")
    p.add_argument("--work-dir","--trained-workspace", type=Path)
    if phase=="train":
        p.add_argument("--resume", action="store_true")
        p.add_argument("--smoke", action="store_true", help="One training step for an external baseline")
    else:
        p.add_argument("--verify", action="store_true", help="Check archived ranks, metrics and candidate pools without loading a model")
    args = p.parse_args()
    if args.model == "QuAlign":
        args.model = "QRA"  # Keep archived run directories and model keys compatible.
    if getattr(args,"verify",False):
        from arta.verification import verify
        return verify(ROOT)
    if not args.dataset:
        p.error("--dataset is required")
    if phase=="test" and args.scenario=="both":
        p.error("Choose one scenario per evaluation")
    os.chdir(ROOT)
    work = (args.work_dir or ROOT/"runs"/args.model/args.dataset).resolve()
    if args.model in ("GraIL","QRA"):
        if getattr(args,"smoke",False):
            p.error("Use --smoke for an external baseline only")
        variant = "grail" if args.model=="GraIL" else "full"
        common = ["--dataset",args.dataset,"--scenario",args.scenario]
        if phase=="train":
            from arta.training import main as train
            return train(common+["--work-dir",str(work),"--variant",variant]+(["--resume"] if args.resume else []))
        from arta.evaluation import main as test
        return test(common+["--trained-workspace",str(work),"--variant",variant])
    if ROOT not in work.parents:
        p.error("External baseline work directories must be under the repository")
    os.environ.update(QRA_WORK=str(work), QRA_PHASE=phase,QRA_SCENE=args.scenario)
    sys.path.insert(0,str(ROOT/"baselines/adapters"))
    smoke=getattr(args,"smoke",False)
    if args.model in GRAPH:
        module, name = GRAPH[args.model]
        adapter=importlib.import_module(module)
        from graph_runner import run
        return run(getattr(adapter,name),Path(adapter.__file__),args.dataset,smoke)
    if args.model in ("MoKGR","HiMod"):
        from propagation_adapter import run
        return run(args.model,args.dataset,smoke)
    module = "siailp_adapter" if args.model=="SiaILP" else "ilp_sage_adapter"
    return importlib.import_module(module).run(args.dataset,smoke)

