"""The frozen WN FULL readout recipe on each new split, without ablation arms."""

import os

for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ.setdefault(k, "1")
from pathlib import Path
from types import SimpleNamespace
import argparse, copy, hashlib, json, random, time
import dgl, lmdb, numpy as np, torch
from arta.workspace import residual_input_dir, validation_dir
import subgraph_extraction.datasets as datasets
from controlled.train import prepare_data, seed_all
from controlled.train_reference import reference_params
from controlled.paired_training_context import attach_pair_consistent_training_context
from controlled.numeric_input_loader import sha256
from controlled.artifact_io import atomic_json, verify_hashes
from controlled.native_pair_consistent_feature_stacked import RawFeatureStacked
from controlled.frozen_root_context_head import root_inputs, extract_sparse_root_inputs, BoundedRootHead
from controlled.frozen_global_context_head import FrozenGlobalContextModel
from controlled.frozen_global_context_head_scoring import score_checkpoints as global_score
from controlled.score_checkpoints_batch_first import score_checkpoints as CPU_score
from controlled.node_role_ragged_scenario_inputs import scenario_inputs
from controlled.sparse_node_scenario_inputs import close_inputs
from controlled.independent_node_ragged_metrics import calculate
from controlled.lmdb_records import roots, records
from controlled.full_training_checkpoints import save_full_state, validate


def probe(inputs, model, checkpoint, target):
    n = min(128, len(inputs.graphs))
    p = SimpleNamespace(
        graphs=inputs.graphs[:n], arrays=inputs.arrays, relations=inputs.relations[:n], inverse=np.arange(n)
    )
    cpu, _ = CPU_score(p, model, [checkpoint], "cpu")
    gpu, _ = global_score(p, model, [checkpoint], "cuda:0")
    error = float(np.max(np.abs(cpu - gpu)))
    assert error <= 1e-10 and np.array_equal(np.round(cpu, 8), np.round(gpu, 8))
    np.savez_compressed(target, cpu=cpu, gpu=gpu)
    return error


def prepare(ds, task, root, hop):
    selection = json.loads((validation_dir(ds, "inductive", backbone=True) / "selection.json").read_text())
    assert not selection["TEST_used_for_selection"]
    cp = selection["source_training_checkpoint"]
    verify_hashes(
        {
            cp: selection["source_training_checkpoint_sha256"],
            selection["selected_model"]: selection["selected_model_sha256"],
        }
    )
    model = torch.load(selection["selected_model"], map_location="cpu").eval()
    model.load_state_dict(torch.load(cp, map_location="cpu"))
    assert model.query_feature_ablation == "full"
    info = json.loads(Path("audit/graph_preparation", ds + ".json").read_text())
    p = reference_params(ds, ds + "-paperfinal-head-cache", "confirm2")
    p.hop = hop
    p.cache_enclosing_neighborhoods = hop == 3
    p.db_path = info["training_cache"]
    p.device = torch.device("cpu")
    native, unused, mapping = prepare_data(p)
    positive_records = records(native.main_env, native.db_pos)
    positives = np.asarray([roots(positive_records[i]) for i in range(len(native))], dtype=np.int64)
    n = len(positives)
    known = set(map(tuple, positives))
    entities = np.unique(positives[:, :2])
    rng = np.random.RandomState(20261024)
    candidates = np.empty((n, 16, 3), dtype=np.int64)
    for i, (h, t, r) in enumerate(positives):
        seen = set()
        for j in range(16):
            while True:
                entity = int(entities[rng.randint(len(entities))])
                query = (entity, int(t), int(r)) if rng.randint(2) == 0 else (int(h), entity, int(r))
                if query[0] != query[1] and query not in known and query not in seen:
                    break
            seen.add(query)
            candidates[i, j] = query
    rawpath = Path("data") / ds / f"paperfinal_head16_seed20261024_hop{hop}_v1"

    def sampler(adj, triplets, num_neg_samples_per_link, **kwargs):
        assert num_neg_samples_per_link == 16 and set(map(tuple, triplets)) == known
        return positives.copy(), candidates.transpose(1, 0, 2).reshape(-1, 3).copy()

    if not rawpath.exists():
        p.db_path = str(rawpath)
        p.file_paths = {"train": "data/" + ds + "/train.txt"}
        p.num_workers = 2
        p.num_neg_samples_per_link = 16
        original = datasets.sample_neg
        datasets.sample_neg = sampler
        try:
            datasets.generate_subgraph_datasets(
                p, splits=["train"], saved_relation2id=mapping, max_label_value=native.max_n_label
            )
        finally:
            datasets.sample_neg = original
    # Retain the original positive graphs exactly, as in the V1 root cache.
    env = lmdb.open(str(rawpath), max_dbs=8, map_size=max(1024**3, 4 * (rawpath / "data.mdb").stat().st_size))
    try:
        db = env.open_db(b"train_pos")
        negative = env.open_db(b"train_neg")
        observed = records(env, negative)
        assert len(observed) == 16 * n
        assert all(roots(observed[i + j * n]) == tuple(candidates[i, j]) for i in range(n) for j in range(16))
        with env.begin(db=db, write=True) as tx:
            for i, value in positive_records.items():
                tx.put(("%08d" % i).encode(), value)
        env.sync()
    finally:
        env.close()
    raw = datasets.SubgraphDataset(
        str(rawpath),
        "train_pos",
        "train_neg",
        {"train": "data/" + ds + "/train.txt"},
        included_relations=mapping,
        add_traspose_rels=False,
        num_neg_samples_per_link=16,
        use_kge_embeddings=False,
        dataset=ds,
        file_name="train",
    )
    assert (
        len(raw) == n
        and raw.id2entity == native.id2entity
        and list(raw.max_n_label) == list(native.max_n_label)
    )
    raw = attach_pair_consistent_training_context(raw, "full")
    features = np.empty((n, 17, 16), dtype=np.float64)
    base = np.empty((n, 17), dtype=np.float64)
    scorer = RawFeatureStacked(model, [cp], "cuda:0")
    with torch.no_grad():
        for start in range(0, n, 16):
            stop = min(start + 16, n)
            rows = [raw[i] for i in range(start, stop)]
            graphs = []
            relations = []
            for row in rows:
                graphs.extend([row[0]] + row[3])
                relations.extend([row[2]] + row[5])
            graph = dgl.batch(graphs)
            rel = torch.tensor(relations, device="cuda:0", dtype=torch.long)
            base[start:stop] = scorer(graph, rel).reshape(stop - start, 17).cpu().numpy()
            graph.ndata["feat"] = graph.ndata["feat"].double()
            f, _ = root_inputs(graph, rel.cpu(), model.original_drnl_dim, "full")
            features[start:stop] = f.numpy().reshape(stop - start, 17, 16)
            if start % 256 == 0:
                atomic_json(
                    root / "progress.json",
                    dict(
                        status="computing_TRAIN16_frozen_backbone",
                        rows=stop,
                        total=n,
                        updated=time.time(),
                        TEST_read=False,
                    ),
                )
    assert np.isfinite(base).all() and np.isfinite(features).all()
    tf = root / "TRAIN-root-inputs.npz"
    np.savez_compressed(
        tf, features=features, base_scores=base, positive_triples=positives, candidates=candidates
    )
    inputs, offsets, meta, cache, candidate, metadata, counts = scenario_inputs(
        ds + "_ind", "valid", hop, model, "full", 2026, 50
    )
    try:
        assert meta["visible_splits"] == ["train", "valid"] and not any(counts.values())
        vf, _ = extract_sparse_root_inputs(inputs, model.original_drnl_dim, "full")
        with np.load(selection["selected_scores"], allow_pickle=False) as z:
            vb = z["raw_scores"].copy()
            assert np.array_equal(z["offsets"], offsets)
        assert len(vb) == len(vf) == offsets[-1]
        _, first = np.unique(inputs.inverse, return_index=True)
        for i in range(min(16, len(inputs.graphs))):
            graph = dgl.batch([inputs.graphs[i]])
            graph.ndata["feat"] = graph.ndata["feat"].double()
            f, _ = root_inputs(
                graph, torch.tensor([int(inputs.relations[i])]), model.original_drnl_dim, "full"
            )
            assert np.max(np.abs(f.numpy()[0] - vf[first[i]])) <= 1e-12
        vfpath = root / "VALID-root-inputs.npz"
        np.savez_compressed(vfpath, features=vf, base_scores=vb, offsets=offsets)
    finally:
        close_inputs(inputs)
    for e in {id(s.main_env): s.main_env for s in [native, unused, raw]}.values():
        e.close()
    certificate = dict(
        status="complete",
        dataset=ds,
        created=time.time(),
        TRAIN_positive_rows=n,
        TRAIN_negatives_per_positive=16,
        negative_sampler_seed=20261024,
        TRAIN_known_truth_negative_collisions=0,
        duplicate_negatives_per_positive=0,
        self_loop_negatives=0,
        TRAIN_positive_graph_records_retained=True,
        TRAIN_pair_consistent_context=True,
        TRAIN_only_support=True,
        TEST_read=False,
        parameters_fitted=False,
        parent_selection=selection,
        raw16_cache=str(rawpath),
        raw16_cache_sha256=sha256(rawpath / "data.mdb"),
        files_sha256={str(f): sha256(f) for f in [tf, vfpath]},
    )
    atomic_json(root / "certificate.json", certificate)


def fit(ds, task, root, out, hop):
    cert = json.loads((root / "certificate.json").read_text())
    verify_hashes(cert["files_sha256"])
    parent = cert["parent_selection"]
    base = torch.load(parent["selected_model"], map_location="cpu").eval()
    base.load_state_dict(torch.load(parent["source_training_checkpoint"], map_location="cpu"))
    settings = task["head"]
    with np.load(root / "TRAIN-root-inputs.npz", allow_pickle=False) as z:
        tx = torch.tensor(z["features"], device="cuda:0", dtype=torch.float32)
        ts = torch.tensor(z["base_scores"], device="cuda:0", dtype=torch.float32)
    with np.load(root / "VALID-root-inputs.npz", allow_pickle=False) as z:
        vx = torch.tensor(z["features"], device="cuda:0", dtype=torch.float64)
        vs = torch.tensor(z["base_scores"], device="cuda:0", dtype=torch.float64)
        offsets = z["offsets"].copy()
    with np.load(parent["selected_scores"], allow_pickle=False) as z:
        metadata = {k: z[k].copy() for k in z.files if k not in ["raw_scores", "offsets"]}
    seed_all(2026)
    torch.set_num_threads(1)
    head = BoundedRootHead(
        float(ts.double().mean()), float(ts.double().std(unbiased=False)), 5.0, settings["hidden"]
    )
    model = FrozenGlobalContextModel(base, head)
    model.parent_checkpoint = parent["source_training_checkpoint"]
    model.parent_checkpoint_sha256 = parent["source_training_checkpoint_sha256"]
    assert sum(v.numel() for v in head.parameters()) == 609
    (out / "checkpoints").mkdir(exist_ok=True)
    full_path = out / "last_full_checkpoint.pth"
    job_digest = hashlib.sha256(
        json.dumps(
            dict(dataset=ds, settings=settings, cache_sha256=sha256(root / "certificate.json")),
            sort_keys=True,
        ).encode()
    ).hexdigest()
    existing = []
    for path in ([full_path] if full_path.exists() else []) + list(
        (out / "resume_snapshots").glob("*.full.pth")
    ):
        try:
            value = torch.load(path, map_location="cpu")
            validate(value, job_digest)
            assert value.get("training_kind") == "head"
            existing.append((value["epoch"], path == full_path, str(path), value))
        except Exception as exc:
            atomic_json(
                out / "resume-rejected-state.json", dict(path=str(path), error=repr(exc), created=time.time())
            )
    if not (out / "model_template.pth").exists():
        torch.save(model, out / "model_template.pth")
    else:
        assert (
            existing
        ), "A previous template exists without any valid complete optimizer/RNG state; refusing to overwrite it"
    head = head.cuda().train()
    optimizer = torch.optim.Adam(head.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    generator = torch.Generator().manual_seed(2026)
    history = []
    start = 0
    if existing:
        epoch, _, path, saved = max(existing, key=lambda r: r[:3])
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["shuffle_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        np.random.set_state(saved["numpy_rng"])
        random.setstate(saved["python_rng"])
        history = saved["history"]
        start = epoch + 1
        verify_hashes(
            {
                n: r[k]
                for r in history
                for n, k in [(r["checkpoint"], "checkpoint_sha256"), (r["scores"], "scores_sha256")]
            }
        )
        atomic_json(
            out / "resume-info.json",
            dict(
                source=path,
                next_epoch=start,
                complete_optimizer_and_RNG_restored=True,
                created=time.time(),
                TEST_read=False,
            ),
        )

    def persist(epoch):
        saved = dict(
            training_kind="head",
            epoch=epoch,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            job_sha256=job_digest,
            history=history,
            shuffle_rng=generator.get_state(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(),
            numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),
        )
        save_full_state(full_path, saved, settings["epochs"])

    for epoch in range(start, settings["epochs"] + 1):
        if epoch:
            head.train()
            permutation = torch.randperm(len(tx), generator=generator)
            total = 0.0
            for at in range(0, len(tx), settings["batch_size"]):
                index = permutation[at : at + settings["batch_size"]].cuda()
                optimizer.zero_grad(set_to_none=True)
                prediction = head(tx[index], torch.ones_like(ts[index]), ts[index])
                loss = (
                    torch.nn.functional.cross_entropy(
                        prediction / settings["temperature"],
                        torch.zeros(len(index), device="cuda:0", dtype=torch.long),
                    )
                    * settings["temperature"]
                )
                assert bool(torch.isfinite(loss))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), settings["gradient_clip"])
                optimizer.step()
                total += float(loss.detach()) * len(index)
            atomic_json(
                out / "training-state.json",
                dict(
                    epoch=epoch,
                    epochs=settings["epochs"],
                    loss=total / len(tx),
                    updated=time.time(),
                    TEST_read=False,
                ),
            )
        if epoch not in settings["checkpoint_epochs"]:
            persist(epoch)
            continue
        cp = out / "checkpoints" / ("epoch-%03d.pth" % epoch)
        torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, cp)
        with torch.no_grad():
            evaluation = copy.deepcopy(head).double().cuda().eval()
            raw = evaluation(vx, torch.ones_like(vs), vs).cpu().numpy()
        if epoch == 0:
            assert np.array_equal(raw, vs.cpu().numpy())
        archive_path = out / ("epoch-%03d-VALID-scores.npz" % epoch)
        np.savez_compressed(archive_path, raw_scores=raw, offsets=offsets, **metadata)
        metrics = calculate(archive_path, 8)["metrics"]
        history.append(
            dict(
                epoch=epoch,
                metrics=metrics,
                checkpoint=str(cp),
                checkpoint_sha256=sha256(cp),
                scores=str(archive_path),
                scores_sha256=sha256(archive_path),
            )
        )
        atomic_json(out / "history.json", history)
        persist(epoch)
    floors = task.get("archived_head_VALID_floors", {})
    eligible = [
        row for row in history if all(row["metrics"][metric] > value for metric, value in floors.items())
    ]
    if not eligible:
        raise RuntimeError("No readout checkpoint exceeded the archived VALID thresholds: " + repr(floors))
    best = max(eligible, key=lambda r: (r["metrics"]["Hits@10"], r["metrics"]["MRR"], -r["epoch"]))
    selected = torch.load(out / "model_template.pth", map_location="cpu").eval()
    selected.load_state_dict(torch.load(best["checkpoint"], map_location="cpu"))
    assert all(torch.equal(v, base.state_dict()[k]) for k, v in selected.base.state_dict().items())
    inputs, offsets, meta, cache, candidate, metafile, counts = scenario_inputs(
        ds + "_ind", "valid", hop, selected.base, "full", 2026, 50
    )
    try:
        error = probe(inputs, selected, best["checkpoint"], out / "selected-CPU-GPU-proof.npz")
        actual, _ = global_score(inputs, selected, [best["checkpoint"]], "cuda:0")
        with np.load(best["scores"], allow_pickle=False) as z:
            expected = z["raw_scores"].copy()
        full_error = float(np.max(np.abs(actual[0] - expected)))
        assert full_error <= 1e-10 and np.array_equal(np.round(actual[0], 8), np.round(expected, 8))
        assert not any(counts.values())
    finally:
        close_inputs(inputs)
    torch.save(selected, out / "selected_model.pth")
    report = dict(
        status="complete_scenario_VALID_only",
        dataset=ds,
        scenario="inductive",
        variant="full",
        selected_epoch=best["epoch"],
        hop=hop,
        selected_model=str(out / "selected_model.pth"),
        selected_model_sha256=sha256(out / "selected_model.pth"),
        source_training_checkpoint=best["checkpoint"],
        source_training_checkpoint_sha256=best["checkpoint_sha256"],
        metrics=best["metrics"],
        selected_scores=best["scores"],
        scores_sha256=best["scores_sha256"],
        selection_rule="Hits10_then_MRR_then_earliest",
        archived_VALID_floors=floors,
        history=history,
        CPU_GPU_max_abs=error,
        whole_VALID_canonical_max_abs=full_error,
        backbone_frozen_bitwise_unchanged=True,
        additional_parameters=609,
        head_bound=5.0,
        cache_certificate_sha256=sha256(root / "certificate.json"),
        TRAIN_head_settings=settings,
        TEST_used_for_selection=False,
    )
    atomic_json(out / "selection.json", report)
    atomic_json(
        out / "complete.json",
        dict(status="complete", finished=time.time(), report_sha256=sha256(out / "selection.json")),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--phase", choices=["cache", "fit"], required=True)
    a = ap.parse_args()
    os.chdir(os.environ["ARTA_ABLATION_ROOT"])
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.20)
    assert a.dataset in ["WN18RR_v1", "WN18RR_v2", "WN18RR_v3", "WN18RR_v4"]
    plan = json.loads(Path("plan/training.json").read_text())
    task = next(t for t in plan["terminal"] if t["dataset"] == a.dataset and t["scenario"] == "inductive")
    assert task["head_bound"] == 5.0
    root = residual_input_dir(a.dataset)
    out = validation_dir(a.dataset, "inductive")
    root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    hop = plan["hop"]
    if a.phase == "cache":
        prepare(a.dataset, task, root, hop)
    else:
        fit(a.dataset, task, root, out, hop)


if __name__ == "__main__":
    main()
