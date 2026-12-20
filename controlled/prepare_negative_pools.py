"""Same negative pools; use existing LMDB handles and certify completed caches."""

from pathlib import Path
import argparse, json, os, random, shutil, time
import lmdb, numpy as np, torch
from subgraph_extraction.datasets import generate_subgraph_datasets
from controlled.train_reference import reference_params
from controlled.train import prepare_data
from controlled.artifact_io import atomic_json, verify_hashes
from controlled.numeric_input_loader import sha256
from controlled.lmdb_records import roots, records, dbhash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", required=True, type=int)
    a = ap.parse_args()
    os.chdir(os.environ["ARTA_ABLATION_ROOT"])
    torch.set_num_threads(1)
    pp = Path("plan/negative_pools.json")
    plan = json.loads(pp.read_text())
    verify_hashes(plan["source_sha256"])
    verify_hashes(plan["data_sha256"])
    task = next(t for t in plan["tasks"] if t["dataset"] == a.dataset and t["seed"] == a.seed)
    reportfile = Path(task["report"])
    assert not reportfile.exists()
    p = reference_params(a.dataset, "paperfinal-negative-cache", "confirm2")
    p.hop = plan["hop"]
    p.cache_enclosing_neighborhoods = p.hop == 3
    p.num_workers = 1
    p.device = torch.device("cpu")
    p.db_path = plan["original_cache_paths"][a.dataset]
    old, valid, mapping = prepare_data(p)
    source = Path(p.db_path)
    source_sha = sha256(source / "data.mdb")
    positive = records(old.main_env, old.db_pos)
    oldnegative = records(old.main_env, old.db_neg)
    keys = [roots(positive[i]) for i in range(len(old))]
    assert len(set(keys)) == len(old)
    known = {(int(h), int(t), int(r)) for r, adj in enumerate(old.ssp_graph) for h, t in zip(*adj.nonzero())}
    raw = Path(task["raw_cache"])
    aligned = Path(task["aligned_cache"])
    recovered = raw.exists() or aligned.exists()
    started = time.time()
    if not raw.exists():
        p.db_path = str(raw)
        np.random.seed(a.seed)
        random.seed(a.seed)
        torch.manual_seed(a.seed)
        generate_subgraph_datasets(
            p, splits=["train"], saved_relation2id=mapping, max_label_value=old.max_n_label
        )
    rawenv = lmdb.open(str(raw), readonly=True, lock=False, max_dbs=8)
    try:
        rp = rawenv.open_db(b"train_pos")
        rn = rawenv.open_db(b"train_neg")
        rawpos = records(rawenv, rp)
        rawneg = records(rawenv, rn)
        lookup = {roots(v): i for i, v in rawpos.items()}
        assert set(lookup) == set(keys) and len(rawneg) == len(old)
        expected = [rawneg[lookup[k]] for k in keys]
        if not aligned.exists():
            aligned.mkdir()
            shutil.copyfile(source / "data.mdb", aligned / "data.mdb")
            env = lmdb.open(
                str(aligned), max_dbs=8, map_size=max(1024**3, 4 * (source / "data.mdb").stat().st_size)
            )
            try:
                db = env.open_db(b"train_neg")
                with env.begin(db=db, write=True) as tx:
                    for i, value in enumerate(expected):
                        tx.put(("%08d" % i).encode(), value)
                env.sync()
            finally:
                env.close()
        env = lmdb.open(str(aligned), readonly=True, lock=False, max_dbs=8)
        try:
            actual = records(env, env.open_db(b"train_neg"))
            assert len(actual) == len(expected) and all(actual[i] == v for i, v in enumerate(expected))
            triples = [roots(actual[i]) for i in range(len(old))]
            assert all(
                r == rp and (h == hp or t == tp) and h != t and (h, t, r) not in known
                for (hp, tp, rp), (h, t, r) in zip(keys, triples)
            )
            handles = {
                b"train_pos": (old.main_env, old.db_pos),
                b"valid_pos": (valid.main_env, valid.db_pos),
                b"valid_neg": (valid.main_env, valid.db_neg),
            }
            unchanged = {}
            for name, (original_env, db) in handles.items():
                reference = dbhash(original_env, db)
                now = dbhash(env, env.open_db(name))
                assert reference == now
                unchanged[name.decode()] = reference
        finally:
            env.close()
    finally:
        rawenv.close()
    assert sha256(source / "data.mdb") == source_sha
    changed = sum(t != roots(oldnegative[i]) for i, t in enumerate(triples))
    assert changed > 0
    for e in {id(x.main_env): x.main_env for x in [old, valid]}.values():
        e.close()
    files = {
        str(f): sha256(f)
        for d in [raw, aligned]
        for f in d.rglob("*")
        if f.is_file() and f.name != "lock.mdb"
    }
    result = dict(
        status="complete",
        dataset=a.dataset,
        hop=p.hop,
        negative_pool_seed=a.seed,
        original_cache=str(source),
        original_cache_sha256=source_sha,
        raw_cache=str(raw),
        aligned_cache=str(aligned),
        TRAIN_pairs=len(keys),
        changed_negative_pairs=changed,
        novel_negative_triples_vs_original=len(set(triples) - set(map(roots, oldnegative.values()))),
        unique_negative_triples=len(set(triples)),
        TRAIN_known_truth_negative_collisions=0,
        wrong_corruption_sides=0,
        self_loop_negatives=0,
        TRAIN_positive_order_and_records_unchanged=True,
        VALID_records_unchanged=True,
        unchanged_db_sha256=unchanged,
        max_label_value=list(map(int, p.max_label_value)),
        relation2id=mapping,
        files_sha256=files,
        TEST_used=False,
        negative_sampling_support="TRAIN only",
        bookkeeping_source_splits=["train", "valid"],
        source_plan_sha256=sha256(pp),
        seconds=time.time() - started,
        finished=time.time(),
        recovered_preexisting_cache_after_metadata_handle_limit=recovered,
        scientific_sampling_algorithm_changed=False,
        execution_source_sha256=sha256("controlled/prepare_negative_pools.py"),
    )
    atomic_json(reportfile, result)
    print(
        json.dumps({k: v for k, v in result.items() if k not in ["files_sha256", "relation2id"]}), flush=True
    )


if __name__ == "__main__":
    main()
