"""Prepare one shared TRAIN/VALID graph cache for a later dataset version."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import argparse, hashlib, json, shutil, time
import torch
from controlled.train_reference import reference_params
from controlled.train import prepare_data
from controlled.artifact_io import atomic_json
from controlled.numeric_input_loader import sha256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    os.chdir(os.environ["ARTA_ABLATION_ROOT"])
    torch.set_num_threads(1)
    source = Path(os.environ["ARTA_ABLATION_ROOT"])
    ds = a.dataset
    assert any(ds.startswith(s) for s in ["WN18RR_v", "fb237_v", "nell_v"]) and ds[-1] in "1234"
    report = Path("audit/graph_preparation") / (ds + ".json")
    report.parent.mkdir(exist_ok=True)
    assert not report.exists()
    files = {}
    for dataset in [ds, ds + "_ind"]:
        for split in ["train", "valid", "test"]:
            src = source / "data" / dataset / (split + ".txt")
            dst = Path("data") / dataset / src.name
            dst.parent.mkdir(exist_ok=True)
            if dst.exists():
                assert sha256(dst) == sha256(src)
            else:
                shutil.copyfile(src, dst)
            files[str(dst)] = sha256(dst)
    mapping_src = source / "roughsets/output" / (ds + "_relation2id.json")
    mapping_dst = Path("roughsets/output") / mapping_src.name
    assert mapping_src.is_file()
    if mapping_dst.exists():
        assert sha256(mapping_dst) == sha256(mapping_src)
    else:
        shutil.copyfile(mapping_src, mapping_dst)
    plan = json.loads(Path("plan/negative_pools.json").read_text())
    p = reference_params(ds, ds + "-paperfinal-cache", "confirm2")
    p.hop = plan["hop"]
    p.num_workers = 2
    p.device = torch.device("cpu")
    p.db_path = plan["original_cache_paths"][ds]
    if p.hop == 3:
        p.cache_enclosing_neighborhoods = True
    start = time.time()
    train, valid, mapping = prepare_data(p)
    # The graph constructor reads only these two files, even though TEST raw
    # files have been preserved for the separate, later frozen evaluation.
    assert set(p.file_paths) == {"train", "valid"}
    known = {
        (int(h), int(t), int(r)) for r, adj in enumerate(train.ssp_graph) for h, t in zip(*adj.nonzero())
    }
    from subgraph_extraction.datasets import deserialize

    roots = lambda blob: tuple(
        int(v) for v in (lambda d: (d["nodes"][0], d["nodes"][1], d["r_label"]))(deserialize(blob))
    )

    # Serialization field names can vary; use the same explicit order as the
    # frozen original extractor instead of relying on tuple positions below.
    def trip(blob):
        nodes, r, _, _ = deserialize(blob).values()
        return int(nodes[0]), int(nodes[1]), int(r)

    positives = []
    negatives = []
    for db, out in [(train.db_pos, positives), (train.db_neg, negatives)]:
        with train.main_env.begin(db=db) as tx:
            for key, value in tx.cursor():
                if len(key) == 8 and key.isdigit():
                    out.append(trip(bytes(value)))
    assert len(positives) == len(negatives) == len(train) and set(positives) == known
    assert not any(t in known for t in negatives)
    assert all(
        r == rp and (h == hp or t == tp) and h != t for (hp, tp, rp), (h, t, r) in zip(positives, negatives)
    )
    value = dict(
        status="complete",
        dataset=ds,
        hop=p.hop,
        created=time.time(),
        seconds=time.time() - start,
        TRAIN_pairs=len(train),
        VALID_pairs=len(valid),
        training_cache=p.db_path,
        training_cache_sha256=sha256(Path(p.db_path) / "data.mdb"),
        raw_data_sha256=files,
        relation_mapping_sha256=sha256(mapping_dst),
        relation2id=mapping,
        original_drnl_dim=int(train.n_feat_dim),
        max_label_value=list(map(int, train.max_n_label)),
        preparation_seed=1729,
        training_and_graph_preparation_read_TEST=False,
        TRAIN_known_truth_negative_collisions=0,
        TRAIN_positive_set_equals_support=True,
        TRAIN_positive_negative_alignment_verified=True,
    )
    for e in {id(x.main_env): x.main_env for x in [train, valid]}.values():
        e.close()
    atomic_json(report, value)
    print(json.dumps(value), flush=True)


if __name__ == "__main__":
    main()
