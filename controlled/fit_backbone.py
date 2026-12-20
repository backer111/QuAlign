"""Fit the GraIL or GraIL-QRA backbone for one training stage."""

import os

for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ.setdefault(key, "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import argparse, copy, json, random, time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from controlled.train_reference import reference_params
from controlled.train import prepare_data, FrozenGraphs, seed_all
from controlled.paired_training_context import attach_pair_consistent_training_context
from controlled.native_pair_consistent_feature_ablation import (
    NativePairConsistentFeatureAblationClassifier,
)
from controlled.paired_context_view_training import PairedContextViewClassifier
from controlled.chunked_rgcn_execution import enable_chunked_execution, legacy_inference_copy
from controlled.node_role_recording import serializable_config
from controlled.artifact_io import atomic_json, verify_hashes
from controlled.numeric_input_loader import sha256
from subgraph_extraction.datasets import SubgraphDataset
from utils.graph_utils import collate_dgl, move_batch_to_device_dgl
from model.dgl.graph_classifier import GraphClassifier


class ThreePools(Dataset):
    def __init__(self, sources, kind, max_bytes):
        self.pools = [FrozenGraphs(s, max_bytes=max_bytes // 3) for s in sources]
        self.kind = kind
        self.epoch = 0

    def __len__(self):
        return len(self.pools[0])

    def __getitem__(self, i):
        row = self.pools[0][i]
        if self.kind == "cyclic3":
            return self.pools[self.epoch % 3][i]
        neg = []
        labels = []
        relations = []
        for pool in self.pools:
            other = pool[i]
            assert other[1:3] == row[1:3]
            a, b = row[0], other[0]
            assert a.number_of_nodes() == b.number_of_nodes() and a.number_of_edges() == b.number_of_edges()
            assert all(torch.equal(x, y) for x, y in zip(a.edges(), b.edges()))
            assert all(torch.equal(a.ndata[k], b.ndata[k]) for k in a.ndata)
            assert all(torch.equal(a.edata[k], b.edata[k]) for k in a.edata)
            neg.extend(other[3])
            labels.extend(other[4])
            relations.extend(other[5])
        assert len(neg) == 3 and all(r == row[2] for r in relations)
        return row[0], row[1], row[2], neg, labels, relations


def parity(model, train):
    # Actual TRAIN graphs, never TEST. Independent original-layer CPU/GPU
    # forward also checks the model being saved for canonical evaluation.
    batch = collate_dgl([train[i] for i in range(min(2, len(train)))])
    values = []
    for device in ["cpu", "cuda:0"]:
        m = copy.deepcopy(model).to(device).double().eval()
        positive, _, _, _ = move_batch_to_device_dgl(batch, torch.device(device))
        graph, relation = positive
        graph = graph.local_var()
        for k, v in list(graph.ndata.items()):
            if v.is_floating_point():
                graph.ndata[k] = v.double()
        for k, v in list(graph.edata.items()):
            if v.is_floating_point():
                graph.edata[k] = v.double()
        with torch.no_grad():
            values.append(m((graph, relation)).detach().cpu().numpy())
        del m
    error = float(np.max(np.abs(values[0] - values[1])))
    assert error <= 1e-10 and np.array_equal(np.round(values[0], 8), np.round(values[1], 8))
    return error, values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    os.chdir(os.environ["ARTA_ABLATION_ROOT"])
    jobpath = Path(a.job)
    j = json.loads(jobpath.read_text())
    digest = sha256(jobpath)
    assert j["variant"] in ("full", "grail") and j["seed"] == 2026 and not j["TEST_used_for_selection"]
    full = j["variant"] == "full"
    verify_hashes(j["source_sha256"])
    verify_hashes(j["TRAIN_VALID_sha256"])
    prep = Path("audit/graph_preparation") / (j["dataset"] + ".json")
    info = json.loads(prep.read_text())
    assert info["status"] == "complete" and not info["training_and_graph_preparation_read_TEST"]
    assert sha256(Path(info["training_cache"]) / "data.mdb") == info["training_cache_sha256"]
    out = Path(j["run"])
    assert not (out / "complete.json").exists()
    if out.exists() and not a.resume:
        raise RuntimeError("Refusing to overwrite existing run")
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    statepath = Path("audit/training") / (out.name + ".json")
    statepath.parent.mkdir(exist_ok=True)
    state = dict(
        pid=os.getpid(),
        status="preparing_inputs",
        started=time.time(),
        job_sha256=digest,
        run=str(out),
        dataset=j["dataset"],
        stage=j["stage"],
        TEST_read=False,
    )
    atomic_json(statepath, state)
    try:
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(0.30)
        p = reference_params(j["dataset"], out.name, "confirm2")
        for k, v in j["hyperparameters"].items():
            setattr(p, k, v)
        p.hop = info.get("hop", p.hop)
        p.num_neg_samples_per_link = info.get("negatives_per_positive", 1)
        if "hop" in j["hyperparameters"] and j["hyperparameters"]["hop"] != p.hop:
            raise ValueError("TRAIN cache uses a different radius")
        p.db_path = info["training_cache"]
        p.num_workers = 0
        p.device = torch.device("cpu")
        p.use_relative_context = False
        p.pair_context_masking = True
        p.query_feature_ablation = "full"
        p.query_feature_dropout_p = j["query_dropout"]
        p.full_view_probability = j["full_view_probability"]
        train, valid, mapping = prepare_data(p)
        original_dim = p.inp_dim
        if full:
            p.original_drnl_dim = original_dim
            p.node_context_dim = 32
            p.node_context_mode = "full"
            p.inp_dim = original_dim + 32
        kind = j["loss"]
        sources = [train]
        if kind in ["cyclic3", "hard3", "hybrid3", "listwise3"] and p.num_neg_samples_per_link == 1:
            pools = j["negative_pools"]
            assert len(pools) == 3 and pools[0] == p.db_path
            for cert in j["negative_pool_certificates"]:
                report = json.loads(Path(cert).read_text())
                assert (
                    report["status"] == "complete"
                    and not report["TEST_used"]
                    and report["TRAIN_positive_order_and_records_unchanged"]
                    and report["VALID_records_unchanged"]
                    and not report["TRAIN_known_truth_negative_collisions"]
                )
                verify_hashes(report["files_sha256"])
            for path in pools[1:]:
                sources.append(
                    SubgraphDataset(
                        path,
                        "train_pos",
                        "train_neg",
                        p.file_paths,
                        file_name="train",
                        included_relations=mapping,
                        add_traspose_rels=False,
                        num_neg_samples_per_link=1,
                        use_kge_embeddings=False,
                        dataset=p.dataset,
                    )
                )
        if full:
            sources = [attach_pair_consistent_training_context(s, "full") for s in sources]
            assert all(len(s) == len(sources[0]) and s.original_drnl_dim == original_dim for s in sources)
        train = (
            ThreePools(sources, kind, 3 * 1024**3)
            if len(sources) == 3
            else FrozenGraphs(sources[0], max_bytes=3 * 1024**3)
        )
        del valid
        seed_all(j["seed"])
        torch.set_num_threads(1)
        p.device = torch.device("cuda:0")
        if not full:
            model = GraphClassifier(p, mapping)
        elif j.get("paired_views"):
            assert j.get("parent_checkpoint")
            p.view_parent_checkpoint = j["parent_checkpoint"]
            model = PairedContextViewClassifier(p, mapping)
        else:
            model = NativePairConsistentFeatureAblationClassifier(p, mapping)
        parent = j.get("parent_checkpoint")
        if parent:
            assert sha256(parent) == j["parent_checkpoint_sha256"]
            model.load_state_dict(torch.load(parent, map_location="cpu"), strict=True)
        model = model.to(p.device)
        if not a.resume:
            torch.save(model.state_dict(), out / "checkpoints/epoch-000.pth")
            error, values = parity(model, train)
            np.savez_compressed(out / "initial-TRAIN-CPU-GPU-proof.npz", cpu=values[0], gpu=values[1])
            atomic_json(
                out / "preflight.json",
                dict(
                    status="passed",
                    CPU_GPU_max_abs=error,
                    TEST_read=False,
                    proof_sha256=sha256(out / "initial-TRAIN-CPU-GPU-proof.npz"),
                    job_sha256=digest,
                ),
            )
            template = copy.deepcopy(model).cpu().eval()
            torch.save(template, out / "model_template.pth")
            del template
        anchor = {n: v.detach().clone() for n, v in model.named_parameters()}
        enable_chunked_execution(model, 4096, "sparse_sum")
        optimizer = torch.optim.Adam(model.parameters(), lr=p.lr, weight_decay=p.l2)
        generator = torch.Generator().manual_seed(j["seed"])
        loader = DataLoader(
            train,
            batch_size=p.batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=collate_dgl,
            generator=generator,
        )
        if not (out / "config.json").exists():
            config = serializable_config({k: v for k, v in vars(p).items() if not callable(v)})
            config.update(
                job=j,
                job_sha256=digest,
                seed=j["seed"],
                variant=j["variant"],
                architecture=type(model).__name__,
                entity_lookup_embeddings=False,
                TEST_read=False,
                parameter_count=sum(v.numel() for v in model.parameters()),
                source_training_checkpoint=parent,
            )
            atomic_json(out / "config.json", config)
        history = []
        start = 1
        if a.resume:
            saved = torch.load(out / "last_full_checkpoint.pth", map_location="cpu")
            assert saved["job_sha256"] == digest
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            generator.set_state(saved["shuffle_rng"])
            torch.set_rng_state(saved["torch_rng"])
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
            np.random.set_state(saved["numpy_rng"])
            random.setstate(saved["python_rng"])
            history = saved["history"]
            start = saved["epoch"] + 1
        lr_schedule = j.get("learning_rate_by_epoch", {})
        for epoch in range(start, j["epochs"] + 1):
            if str(epoch) in lr_schedule:
                for group in optimizer.param_groups:
                    group["lr"] = lr_schedule[str(epoch)]
            if isinstance(train, ThreePools):
                train.epoch = epoch - 1
            model.train()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            began = time.perf_counter()
            total = 0.0
            for bi, batch in enumerate(loader):
                positive, _, negative, _ = move_batch_to_device_dgl(batch, p.device)
                optimizer.zero_grad(set_to_none=True)
                sp = model(positive).reshape(-1)
                sn = model(negative).reshape(len(sp), -1)
                if kind in ["margin1", "cyclic3"]:
                    loss = torch.nn.functional.margin_ranking_loss(
                        sp, sn.mean(1), torch.ones_like(sp), margin=p.margin, reduction="sum"
                    )
                elif kind in ["hard3", "hybrid3"]:
                    assert sn.shape[1] == 3
                    hard = torch.nn.functional.margin_ranking_loss(
                        sp, sn.max(1).values, torch.ones_like(sp), margin=p.margin, reduction="none"
                    )
                    mean = torch.nn.functional.margin_ranking_loss(
                        sp[:, None].expand_as(sn), sn, torch.ones_like(sn), margin=p.margin, reduction="none"
                    ).mean(1)
                    alpha = j.get("hard_weight", 1.0)
                    loss = (alpha * hard + (1 - alpha) * mean).sum()
                elif kind == "listwise3":
                    assert sn.shape[1] == 3
                    t = j["temperature"]
                    delta = (sn - sp[:, None]) / t
                    loss = (
                        t * torch.logsumexp(torch.cat([torch.zeros_like(delta[:, :1]), delta], 1), 1).mean()
                    )
                    strength = j.get("anchor_strength", 0.0)
                    if strength:
                        loss = loss + 0.5 * strength * sum(
                            (v - anchor[n]).square().sum() for n, v in model.named_parameters()
                        )
                else:
                    raise ValueError(kind)
                assert bool(torch.isfinite(loss))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), p.clip)
                optimizer.step()
                total += float(loss.detach())
                if bi % 100 == 0:
                    state.update(
                        status="training",
                        epoch=epoch,
                        batch=bi + 1,
                        batches_per_epoch=len(loader),
                        updated=time.time(),
                        cuda_peak_mib=torch.cuda.max_memory_allocated() / 1024**2,
                    )
                    atomic_json(statepath, state)
            torch.cuda.synchronize()
            row = dict(
                epoch=epoch,
                loss=total,
                seconds=time.perf_counter() - began,
                cuda_peak_mib=torch.cuda.max_memory_allocated() / 1024**2,
                batches=len(loader),
            )
            history.append(row)
            if epoch in j["checkpoint_epochs"]:
                torch.save(model.state_dict(), out / "checkpoints" / ("epoch-%03d.pth" % epoch))
            saved = dict(
                epoch=epoch,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                job_sha256=digest,
                history=history,
                shuffle_rng=generator.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all(),
                numpy_rng=np.random.get_state(),
                python_rng=random.getstate(),
            )
            temp = out / "last_full_checkpoint.pth.tmp"
            torch.save(saved, temp)
            temp.replace(out / "last_full_checkpoint.pth")
            atomic_json(out / "history.json", history)
            state.update(status="training", epochs_completed=epoch, updated=time.time())
            atomic_json(statepath, state)
            print(json.dumps(row), flush=True)
        complete = dict(
            status="complete",
            epochs_completed=len(history),
            finished=time.time(),
            job_sha256=digest,
            TEST_read=False,
        )
        assert len(history) == j["epochs"]
        atomic_json(out / "complete.json", complete)
        state.update(complete)
        atomic_json(statepath, state)
    except Exception as exc:
        state.update(status="failed", error=repr(exc), updated=time.time())
        atomic_json(statepath, state)
        raise


if __name__ == "__main__":
    main()
