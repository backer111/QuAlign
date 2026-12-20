"""Check frozen candidates, per-query ranks and published CSV summaries."""
import csv
from itertools import product

import numpy as np

from arta.frozen import audit
from arta.training import DATASETS

SCENARIOS = ("inductive", "transductive")
MODELS = (
    "GraIL-native-hop2", "SNRI-hop3", "ConGLR", "LogCo-Lmax2-hop3", "REPORT",
    "REST", "SiaILP", "S2DN", "MoKGR", "ILP-SAGE", "HiMod", "QRA",
)
ABLATIONS = ("v1-full", "v1-without_relation", "v1-without_alignment", "v1-grail")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def verify_pools(root):
    inputs = root / "baselines/inputs"
    sizes = {}
    queries = 0
    for dataset, scene, split in product(DATASETS, SCENARIOS, ("valid", "test")):
        pool = inputs / dataset / scene / split
        queries += audit(pool)
        if split == "test":
            with np.load(pool / "candidates.npz", allow_pickle=False) as archive:
                sizes[dataset, scene] = np.diff(archive["offsets"])
    print(f"Validated {queries} queries in {2 * len(sizes)} pools.")
    return sizes


def verify_ranks(row, ranks, sizes):
    key = row["method"], row["dataset"], row["scenario"]
    counts = sizes[key[1:]]
    values = ranks["__".join(key)] / 2.0
    assert values.shape == counts.shape == (int(row["queries"]),), key
    assert counts.sum() == int(row["candidates"]), key
    assert np.all((values >= 1) & (values <= counts)), key
    metrics = {"MRR": np.mean(1 / values)}
    for k in (1, 3, 5, 10):
        metrics[f"Hits@{k}"] = np.mean(values <= k)
    for name, value in metrics.items():
        assert abs(value - float(row[name])) < 1e-12, (key, name)
    return metrics


def verify_macro(path, scores):
    expected = set(product(MODELS, (*SCENARIOS, "all")))
    for row in read_rows(path):
        model, setting = row["model"], row["setting"]
        expected.remove((model, setting))
        subset = [m for (name, _, scene), m in scores.items()
                  if name == model and setting in (scene, "all")]
        assert int(row["verified_of_24"]) == len(DATASETS) * len(SCENARIOS)
        assert len(subset) == int(row["common_cases"])
        for metric in ("MRR", "Hits@10"):
            mean = 100 * np.mean([m[metric] for m in subset])
            assert abs(mean - float(row[metric + "_pct"])) <= 5.01e-7, (model, setting, metric)
    assert not expected, expected


def verify(root):
    if not __debug__:
        raise RuntimeError("Run verification without Python's -O flag.")
    sizes = verify_pools(root)
    results = root / "results"
    expected = {
        "main": set(product(MODELS, DATASETS, SCENARIOS)),
        "ablation": set(product(ABLATIONS, [d for d in DATASETS if d.endswith("_v1")], SCENARIOS)),
    }
    main = {}
    with np.load(results / "ranks.npz", allow_pickle=False) as ranks:
        assert len(ranks.files) == sum(map(len, expected.values()))
        for group, remaining in expected.items():
            for row in read_rows(results / group / "metrics.csv"):
                key = row["method"], row["dataset"], row["scenario"]
                remaining.remove(key)
                metrics = verify_ranks(row, ranks, sizes)
                if group == "main":
                    main[key] = metrics
            assert not remaining, remaining
    verify_macro(results / "main/macro_percent.csv", main)
    print("Verified 288 main rows, 24 ablation rows and 36 macro summaries.")
