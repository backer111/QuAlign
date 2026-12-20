from settings import WORK, RESULT, PHASE, SCENES_TEST, schedule, selected
"""Run the official MoKGR or HiMod propagator on split-isolated QRT supports."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import types

import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch.nn import functional as F
from torch_scatter import scatter as native_scatter

from common_protocol import (
    ROOT, BASE, OUTPUT, candidate_input, freeze_json, json_atomic, rng_state, restore_rng,
    score_archive, seed_all, sha, torch_atomic,
)
from controlled.protocol import read_triples

SCENES = ('inductive', 'transductive')
MAJOR = {
    'MoKGR': ('6ef606015b0c99cd45c9e1b8c214e6fdf3bad17f', 75, 5),
    'HiMod': ('731028441b6339d7788c78036536d51cdfa31dba', 30, 3),
}
DEVICE = torch.device('cuda:0')


def score_stable_scatter(values, index, dim, dim_size, reduce):
    if torch.is_grad_enabled():
        return native_scatter(values, index, dim=dim, dim_size=dim_size, reduce=reduce)
    assert dim == 0 and reduce == 'sum'
    order = torch.argsort(index, stable=True)
    counts = torch.bincount(index, minlength=dim_size)
    return torch.segment_reduce(values[order], 'sum', lengths=counts)


def options(method, source, dataset):
    tree = ast.parse(source.read_text())
    values = {}
    if method == 'MoKGR':
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr == 'add_argument' and node.args:
                key = ast.literal_eval(node.args[0]).lstrip('-').replace('-', '_')
                for item in node.keywords:
                    if item.arg == 'default':
                        values[key] = ast.literal_eval(item.value)
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute):
                field = node.targets[0]
                if isinstance(field.value, ast.Name) and field.value.id == 'opts':
                    if isinstance(node.value, ast.Constant):
                        values[field.attr] = node.value.value
    else:
        for node in tree.body:
            if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
                continue
            if not isinstance(node.test.left, ast.Constant) or node.test.left.value != dataset:
                continue
            assignment = node.body[0]
            keys = [item.slice for item in assignment.targets[0].elts]
            names = [ast.literal_eval(key.value if isinstance(key, ast.Index) else key) for key in keys]
            values = dict(zip(names, ast.literal_eval(assignment.value)))
        if not values:
            raise RuntimeError('Release has no settings for ' + dataset)
    for field in ('data_path', 'log_file', 'perf_file', 'gpu', 'seed'):
        values.pop(field, None)
    return values


@torch.no_grad()
def compact_hierarchical_options(self, low_relation):
    # The release's cosine matrix repeats identical rows for every edge of the same type.
    weights = self.rela_embed.weight
    count = len(weights)
    similarities = F.cosine_similarity(weights[:, None], weights[None, :], dim=-1)
    frequency = torch.bincount(low_relation, minlength=count).double().unsqueeze(1)
    moments = similarities.double()
    cells = len(low_relation) * count
    average = (moments * frequency).sum() / cells
    deviation = (((moments - average).square() * frequency).sum() / max(cells - 1, 1)).sqrt()
    first = torch.full((count,), len(low_relation), device=weights.device, dtype=torch.long)
    first.scatter_reduce_(0, low_relation, torch.arange(len(low_relation), device=weights.device),
                          reduce='amin', include_self=True)
    present = torch.argsort(first)
    present = present[first[present] < len(low_relation)]
    permitted = (similarities[present] > (average - .12 * deviation).to(similarities.dtype)).nonzero()[:, 1]
    return list(dict.fromkeys(i for i in permitted.tolist() if i < len(low_relation))) or [int(low_relation[0])]


def released_model(method, repo):
    package_name = '_qrt_official_' + method.lower()
    package = types.ModuleType(package_name)
    package.__path__ = [str(repo)]
    sys.modules[package_name] = package
    if method == 'MoKGR':
        names = ['moe', 'models']
    else:
        names = ['models']
    for name in names:
        source = repo / f'{name}.py'
        qualified = f'{package_name}.{name}'
        module = types.ModuleType(qualified)
        module.__file__ = str(source)
        module.__package__ = package_name
        sys.modules[qualified] = module
        code = source.read_text()
        if method == 'MoKGR' and name == 'moe':
            code = code.replace('torch.topk(node_probs, K_l, dim=1)',
                                'torch.topk(node_probs, min(K_l, n_ent), dim=1)')
        elif method == 'MoKGR':
            code = code.replace('from moe import', 'from .moe import')
            code = code.replace('self.moe_for_hops(subs, rels)', 'self.moe_for_hops(subs, rels, mode=mode)')
            code = code.replace('alpha_temp, act, (i+1))', 'alpha_temp, act, (i+1), mode=mode)')
        else:
            code = code.replace('k=self.topk, dim=-1', 'k=min(self.topk, n_ent), dim=-1')
            code = code.replace('repeat(1, self.topk)', 'repeat(1, min(self.topk, n_ent))')
        exec(compile(code, str(source), 'exec'), module.__dict__)
        module.scatter = score_stable_scatter
    if method == 'HiMod':
        module.GNNLayer.get_high_level_options = compact_hierarchical_options
    return module.GNNModel


class SceneGraph:
    def __init__(self, triples, n_ent, n_rel):
        self.n_ent = n_ent
        self.n_rel = n_rel
        self.triples = triples
        loops = np.column_stack((np.arange(n_ent), np.full(n_ent, n_rel * 2), np.arange(n_ent)))
        reverse = triples[:, [2, 1, 0]].copy()
        reverse[:, 1] += n_rel
        self.edges = np.concatenate((triples, reverse, loops)).astype(np.int64)
        self.incidence = csr_matrix((np.ones(len(self.edges)), (np.arange(len(self.edges)), self.edges[:, 0])),
                                    shape=(len(self.edges), n_ent))

    def neighbors(self, nodes):
        active = csr_matrix((np.ones(len(nodes)), (nodes[:, 1], nodes[:, 0])),
                            shape=(self.n_ent, int(nodes[:, 0].max()) + 1))
        edge, batch = self.incidence.dot(active).nonzero()
        selected = torch.from_numpy(np.column_stack((batch, self.edges[edge]))).to(DEVICE)
        _, heads = torch.unique(selected[:, [0, 1]], dim=0, sorted=True, return_inverse=True)
        tails, tail_ids = torch.unique(selected[:, [0, 3]], dim=0, sorted=True, return_inverse=True)
        unchanged = selected[:, 2] == 2 * self.n_rel
        order = heads[unchanged].argsort()
        old = tail_ids[unchanged][order]
        return tails, torch.column_stack((selected, heads, tail_ids)), old


class TrainAndSupport:
    def __init__(self, dataset):
        self.dataset = dataset
        splits = [read_triples(ROOT / 'data' / name / 'train.txt') for name in (dataset, dataset + '_ind')]
        self.relations = sorted({r for _, r, _ in splits[0]})
        self.n_rel = len(self.relations)
        self.entities = [sorted({e for h, _, t in triples for e in (h, t)}) for triples in splits]
        self.mapping = [{value: index for index, value in enumerate(names)} for names in self.entities]
        relation = {value: index for index, value in enumerate(self.relations)}
        encoded = [np.asarray([(index[h], relation[r], index[t]) for h, r, t in records], np.int64)
                   for index, records in zip(self.mapping, splits)]
        self.n_ent, self.n_ent_ind = map(len, self.entities)
        self.train = encoded[0]
        self.graphs = {scene: SceneGraph(rows, len(names), self.n_rel)
                       for scene, names, rows in zip(('transductive', 'inductive'), self.entities, encoded)}
        self.training_graph = None
        order = np.random.RandomState(2026).permutation(len(self.train))
        self.folds = tuple(np.sort(part) for part in np.array_split(order, 5))

    def get_neighbors(self, nodes, mode='transductive'):
        graph = self.training_graph if self.training_graph is not None and mode == 'transductive' else self.graphs[mode]
        return graph.neighbors(nodes)

    def fold(self, epoch):
        selected = self.folds[(epoch - 1) % len(self.folds)]
        mask = np.ones(len(self.train), bool)
        mask[selected] = False
        self.training_graph = SceneGraph(self.train[mask], self.n_ent, self.n_rel)
        forward = self.train[selected]
        backward = forward[:, [2, 1, 0]].copy()
        backward[:, 1] += self.n_rel
        return np.concatenate((forward, backward))


class Evaluation:
    def __init__(self, dataset, scene, split, loader):
        self.scene = scene
        self.arrays, triples, self.certificate = candidate_input(dataset, scene, split, loader.relations)
        meta = self.certificate['source_metadata']
        mapping = loader.mapping[1 if scene == 'inductive' else 0]
        indices = np.asarray([mapping.get(name, -1) for name in meta['entities']], np.int64)
        triples[:, :2] = indices[triples[:, :2]]
        if (triples[:, :2] < 0).any():
            raise RuntimeError('Candidate has an entity absent from the TRAIN-based entity registry')
        direction = np.asarray([side == 'head' for side in meta['sides']], bool)
        offsets = self.arrays['offsets']
        roots = triples[offsets[:-1]]
        query = np.column_stack((np.where(direction, roots[:, 1], roots[:, 0]), roots[:, 2] + direction * loader.n_rel))
        self.queries, lookup = np.unique(query, axis=0, return_inverse=True)
        self.row = np.repeat(lookup, np.diff(offsets))
        self.target = np.where(np.repeat(direction, np.diff(offsets)), triples[:, 0], triples[:, 1])
        self.source_indices = np.asarray(meta['source_indices'])
        order = np.argsort(self.row, kind='stable')
        self.query_offsets = np.split(order, np.cumsum(np.bincount(self.row))[:-1])
        _, self.signatures = np.unique(np.column_stack((self.row, self.target)), axis=0, return_inverse=True)

    @torch.no_grad()
    def measure(self, model, progress, sample=None):
        model.eval()
        scores = np.empty(len(self.row), np.float64)
        checked = []
        limit = len(self.queries) if sample is None else min(sample, len(self.queries))
        with torch.random.fork_rng(devices=[0]):
            for index, (source, relation) in enumerate(self.queries[:limit]):
                # The released length gate and HiMod hierarchy share statistics across each batch.
                # Score a complete individual ranking query with a predeclared, isolated RNG stream.
                torch.manual_seed(2026)
                tensor = model([int(source)], [int(relation)], mode=self.scene)[0]
                positions = self.query_offsets[index]
                values = tensor[torch.as_tensor(self.target[positions], device=DEVICE)].cpu().double().numpy()
                scores[positions] = values
                checked.extend(values.tolist())
                if progress and (index + 1) % 250 == 0:
                    progress(index + 1, len(self.queries))
        if sample is not None:
            return np.asarray(checked)
        pos, neg = (self.arrays[x] for x in ('binary_positive_indices', 'binary_negative_indices'))
        return dict(raw_scores=scores, input_indices=self.signatures, offsets=self.arrays['offsets'],
                    source_indices=self.source_indices, binary_positive_indices=pos, binary_negative_indices=neg,
                    binary_labels=np.r_[np.ones(len(pos)), np.zeros(len(neg))])


def train_loss(model, method, batch, settings):
    prediction = model(batch[:, 0], batch[:, 1])
    if method == 'MoKGR':
        scores, gates, logits = prediction
        extra = (settings['lambda_importance'] * model.moe_for_hops.compute_importance_loss(gates)
                 + settings['lambda_load'] * model.moe_for_hops.compute_load_loss(logits, gates))
    else:
        scores, extra = prediction, 0.
    truth = torch.from_numpy(batch[:, 2].copy()).to(DEVICE)
    # Their released score broadcasting multiplies the sum of per-query loss by batch size.
    return len(batch) * F.cross_entropy(scores, truth, reduction='sum') + extra


def run(method, dataset, smoke):
    seed_all()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    repo = ROOT / 'baselines/upstream' / method / 'inductive'
    settings = options(method, repo / 'train.py', dataset)
    commit, _, _ = MAJOR[method]
    epochs, interval = schedule(method,dataset)
    loader = TrainAndSupport(dataset)
    params = types.SimpleNamespace(**dict(settings, n_rel=loader.n_rel, n_ent=loader.n_ent))
    model = released_model(method, repo)(params, loader).to(DEVICE)
    if method == 'MoKGR':
        model.moe_for_hops.num_entities = loader.n_ent
    optim = torch.optim.Adam(model.parameters(), lr=settings['lr'], weight_decay=settings['lamb'])
    decay = torch.optim.lr_scheduler.ExponentialLR(optim, gamma=settings['decay_rate'])
    work = WORK / method / dataset
    output = RESULT / method / dataset
    config = dict(
        method=method, dataset=dataset, source_commit=commit, adapter_sha256=sha(Path(__file__)),
        original_settings=settings, epochs=epochs, validation_interval=interval,
        source_hashes={path.name: sha(path) for path in sorted(repo.glob('*.py'))},
        protocol_sha256=sha(BASE / 'inputs/protocol_manifest.json'),
        support_hashes={name: sha(ROOT / 'data' / name / 'train.txt') for name in (dataset, dataset + '_ind')},
        training='Five deterministic TRAIN-only folds. Four support folds and one disjoint supervision fold per epoch.',
        evaluation='Fixed support of each scene, isolated source/relation query, score inverse relation for head prediction.',
        evaluation_arithmetic='Deterministic segmented message sums in FP32; retain native scatter in training.',
        restore='Resume same model, Adam, scheduler and all RNG states.',
        entity_embeddings='Released source-entity gates with disjoint unseen embedding rows' if method == 'MoKGR' else 'none',
        adaptations=['Explicit inductive mode in both MoKGR gates; clamp edge budgets when graph is smaller.'
                     if method == 'MoKGR' else 'Exact duplicate-option reduction in released relation selection; clamp topk.'],
    )
    def event(stage, **fields):
        item = dict(method=method, dataset=dataset, stage=stage, pid=os.getpid(), updated=time.time(), **fields)
        if not smoke:
            json_atomic(work / 'progress.json', item)
        print(json.dumps(item), flush=True)
    if PHASE == "test":
        for scene in SCENES_TEST:
            dest = output / scene
            if (dest / 'metrics.json').is_file():
                continue
            began = time.monotonic()
            current = selected(dest)
            path = ROOT / current['model_file']
            assert sha(path) == current['model_sha256']
            state = torch.load(path, map_location='cpu')
            model.load_state_dict(state['model'])
            evaluation = Evaluation(dataset, scene, 'test', loader)
            score = evaluation.measure(model, lambda a, b: event('test', scenario=scene, completed=a, total=b))
            result = score_archive(dest / 'raw_scores.npz', score)
            result.update(method=method, dataset=dataset, scenario=scene, selected_epoch=state['epoch'],
                          candidate_sha256=evaluation.certificate['candidate_sha256'], model_sha256=sha(path),
                          TEST_used_for_selection=False, frozen_selection_sha256=sha(dest / 'frozen_selection.json'))
            json_atomic(dest / 'metrics.json', result)
            event('TEST_complete', scenario=scene, metrics=result['metrics'], elapsed_seconds=time.monotonic() - began)
        event('complete')
    
    
        return
    if smoke:
        train = loader.fold(1)
        model.train()
        loss = train_loss(model, method, train[:8], settings)
        if not torch.isfinite(loss):
            raise RuntimeError('Actual TRAIN batch had non-finite loss')
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                   for p in model.parameters())
        optim.step()
        loader.training_graph = None
        results = {}
        for scene in SCENES:
            validation = Evaluation(dataset, scene, 'valid', loader)
            scores = validation.measure(model, None, sample=4)
            repeat = validation.measure(model, None, sample=4)
            if not np.isfinite(scores).all() or not np.array_equal(scores, repeat):
                raise RuntimeError('Unstable repeated scoring in ' + scene + ': ' + str(np.max(np.abs(scores - repeat))))
            results[scene] = dict(checked=len(scores), candidate_sha256=validation.certificate['candidate_sha256'])
        event('actual_TRAIN_GPU_and_VALID_smoke_passed', loss=float(loss.detach()), validation=results,
              trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
              cuda_peak_mib=torch.cuda.max_memory_allocated() / 2**20)
        return
    freeze_json(work / 'configuration.json', config)
    freeze_json(output / 'parameters.json', dict(configuration=config,
        total_parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
    latest = work / 'latest_state.pt'
    initial, needs_valid, best = 1, False, {}
    if latest.is_file():
        state = torch.load(latest, map_location='cpu')
        if state['configuration'] != config:
            raise RuntimeError('Checkpoint configuration differs')
        model.load_state_dict(state['model'])
        optim.load_state_dict(state['optimizer'])
        decay.load_state_dict(state['scheduler'])
        restore_rng(state['rng'])
        needs_valid, best = state['needs_VALID'], state['best']
        initial = state['epoch'] + int(not needs_valid)

    def checkpoint(epoch, pending):
        torch_atomic(latest, dict(configuration=config, epoch=epoch, needs_VALID=pending, best=best,
                                  model=model.state_dict(), optimizer=optim.state_dict(), scheduler=decay.state_dict(),
                                  rng=rng_state()))
    valid = {}
    for epoch in range(initial, epochs + 1):
        if not needs_valid:
            model.train()
            started = time.monotonic()
            rows = loader.fold(epoch)
            order = np.random.permutation(len(rows))
            batch = settings['n_batch']
            accumulated = 0.
            for step, start in enumerate(range(0, len(rows), batch), 1):
                optim.zero_grad(set_to_none=True)
                loss = train_loss(model, method, rows[order[start:start + batch]], settings)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite training loss')
                loss.backward()
                optim.step()
                accumulated += float(loss.detach())
                if step % 20 == 0:
                    event('training', epoch=epoch, epochs=epochs, batch=step, batches=(len(rows)+batch-1)//batch)
            loader.training_graph = None
            decay.step()
            event('training_epoch_complete', epoch=epoch, seconds=time.monotonic() - started, loss=accumulated)
            needs_valid = epoch % interval == 0 or epoch == epochs
            checkpoint(epoch, needs_valid)
        if needs_valid:
            for scene in SCENES:
                began = time.monotonic()
                if scene not in valid:
                    valid[scene] = Evaluation(dataset, scene, 'valid', loader)
                scores = valid[scene].measure(model, lambda a, b: event(
                    'validation', epoch=epoch, scenario=scene, completed=a, total=b))
                score = score_archive(work / f'latest_VALID_{scene}.npz', scores)
                if score['metrics']['MRR'] > best.get(scene, {}).get('MRR', -1):
                    chosen = work / f'selected_{scene}.pt'
                    torch_atomic(chosen, dict(model=model.state_dict(), epoch=epoch, VALID_metrics=score['metrics']))
                    best[scene] = dict(MRR=score['metrics']['MRR'], epoch=epoch, metrics=score['metrics'],
                                       model_sha256=sha(chosen), model_file=str(chosen.relative_to(ROOT)))
                event('VALID', scenario=scene, epoch=epoch, metrics=score['metrics'],
                      elapsed_seconds=time.monotonic() - began)
            needs_valid = False
            checkpoint(epoch, False)
    for scene in SCENES:
        frozen = dict(method=method, dataset=dataset, scenario=scene, selected_epoch=best[scene]['epoch'],
                      model_file=best[scene]['model_file'], model_sha256=best[scene]['model_sha256'],
                      selection='VALID MRR and earlier epoch', TEST_used_for_selection=False)
        freeze_json(output / scene / 'frozen_selection.json', frozen)
