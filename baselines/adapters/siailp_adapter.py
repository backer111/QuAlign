from arta.frozen import load_pool
from settings import WORK, RESULT, PHASE, SCENES_TEST, schedule, selected
"""SiaILP solo with its released Keras model and QRT's frozen ranking inputs."""

import argparse
import ast
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'baselines'
SOURCE = ROOT / 'baselines/upstream/SiaILP/train.py'
SCENES = ('inductive', 'transductive')
EPOCHS = 10
SAMPLE_ROUNDS = 10
PATH_LENGTH = 3
SEED = 2026
sys.path[:0] = [str(ROOT), str(BASE / 'tools')]
from controlled.protocol import read_triples
from controlled.independent_node_ragged_metrics import calculate
from run_telemetry import atomic_json


def sha(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(2 ** 20), b''):
            digest.update(block)
    return digest.hexdigest()


def freeze(path, data):
    if path.is_file() and json.loads(path.read_text()) != data:
        raise RuntimeError('Immutable experiment declaration changed: ' + str(path))
    if not path.exists():
        atomic_json(path, data)


def original_model(relation_count):
    tree = ast.parse(SOURCE.read_text())
    main = next(node for node in tree.body if isinstance(node, ast.If)
                and isinstance(node.test, ast.Compare) and
                isinstance(node.test.left, ast.Name) and node.test.left.id == '__name__')
    start = next(i for i, statement in enumerate(main.body) if isinstance(statement, ast.Assign)
                 and isinstance(statement.targets[0], ast.Name) and statement.targets[0].id == 'source_path_1')
    stop = next(i for i, statement in enumerate(main.body[start:], start) if isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Call) and isinstance(statement.value.func, ast.Attribute)
                and statement.value.func.attr == 'compile')
    namespace = dict(
        tf=tf, keras=keras, layers=layers, relation2id=range(2 * relation_count),
        lr_schedule=keras.optimizers.schedules.ExponentialDecay(.0005, 10_000, .96, staircase=True),
    )
    block = ast.Module(body=main.body[start:stop + 1], type_ignores=[])
    exec(compile(block, str(SOURCE), 'exec'), namespace)
    model = namespace['model_2']
    # TensorFlow 2.13 otherwise compiles Adam updates with nvcc's optional libdevice.
    model.optimizer.jit_compile = False
    source = keras.Model([namespace[f'source_path_{i}'] for i in (1, 2, 3)], namespace['source_concat'])
    dense = namespace['out_vect']._keras_history.layer
    relation = namespace['rela_embd_']._keras_history.layer
    return model, source, dense, relation


class PathGraph:
    def __init__(self, dataset, entities, relations):
        index = {name: i for i, name in enumerate(entities)}
        mapping = {name: i for i, name in enumerate(relations)}
        raw = read_triples(ROOT / 'data' / dataset / 'train.txt')
        self.dataset = dataset
        self.entities = entities
        self.padding = 2 * len(relations)
        self.triples = np.asarray([(index[h], index[t], mapping[r]) for h, r, t in raw], np.int32)
        groups = [set() for _ in entities]
        for head, tail, relation in self.triples:
            groups[head].add((2 * int(relation), int(tail)))
            groups[tail].add((2 * int(relation) + 1, int(head)))
        self.adjacency = tuple(tuple(sorted(edges)) for edges in groups)
        self.paths = lru_cache(maxsize=None)(self.path_set)

    def path_set(self, root):
        seed = int.from_bytes(hashlib.blake2b(f'{SEED}:{self.dataset}:{root}'.encode(), digest_size=8).digest(),
                              'little')
        rng = random.Random(seed)
        paths = set()
        for _ in range(3):
            found = defaultdict(set)
            calls = [0] * PATH_LENGTH

            def discover(node, path, seen):
                depth = len(path)
                if depth and len(found[node]) < 50:
                    found[node].add(path)
                if depth == PATH_LENGTH or calls[depth] > 20_000:
                    return
                branches = list(self.adjacency[node])
                rng.shuffle(branches)
                for relation, nxt in branches[:50]:
                    calls[depth] += 1
                    if calls[depth] > 20_000:
                        break
                    if nxt not in seen:
                        discover(nxt, path + (relation,), seen | {nxt})

            discover(root, (), {root})
            for patterns in found.values():
                paths.update(patterns)
        return sorted(path + (self.padding,) * (PATH_LENGTH - len(path)) for path in paths)


def sample_channels(rng, graph, head, tail):
    return rng.sample(graph.paths(head), 3) + rng.sample(graph.paths(tail), 3)


def training_arrays(graph, relation_count, progress, smoke=False):
    rng = random.Random(SEED)
    qualified = []
    for entity in range(len(graph.entities)):
        if len(graph.paths(entity)) >= 3:
            qualified.append(entity)
        if (entity + 1) % 500 == 0:
            progress('training_paths', processed=entity + 1, total=len(graph.entities))
        if smoke and len(qualified) >= 100:
            break
    known = {tuple(map(int, row)) for row in graph.triples.tolist()}
    qualified_set = set(qualified)
    triples = [(h, t, r) for h, t, r in sorted(known) if h in qualified_set and t in qualified_set]
    if not triples:
        raise RuntimeError('SiaILP has no TRAIN triples with three paths at each endpoint')
    if smoke:
        triples = triples[:8]
    rounds = 1 if smoke else SAMPLE_ROUNDS
    channels = np.empty((len(triples) * rounds * 6, 6, PATH_LENGTH), np.int32)
    targets = np.empty((len(channels), 1), np.int32)
    labels = np.empty((len(channels), 1), np.float32)
    index = 0
    for round_index in range(rounds):
        rng.shuffle(triples)
        for head, tail, r in triples:
            corrupt_relations = [i for i in range(relation_count) if (head, tail, i) not in known]
            if not corrupt_relations:
                raise RuntimeError('SiaILP requires a filtered relation corruption')
            def replaced_entity(side):
                for _ in range(10_000):
                    e = rng.choice(qualified)
                    item = (e, tail, r) if side == 0 else (head, e, r)
                    if item[0] != item[1] and item not in known:
                        return item
                raise RuntimeError('No eligible TRAIN entity corruption')
            true = (head, tail, r)
            rows = (true, (head, tail, rng.choice(corrupt_relations)), true, replaced_entity(0), true, replaced_entity(1))
            for i, (a, b, relation) in enumerate(rows):
                channels[index] = sample_channels(rng, graph, a, b)
                targets[index, 0] = 2 * relation
                labels[index, 0] = float(i % 2 == 0)
                index += 1
        progress('training_cases', sample_round=round_index + 1, sample_rounds=rounds, generated=index)
    return channels, targets, labels


def candidates(dataset, scenario, split, relations):
    path = BASE / 'inputs' / dataset / scenario / split
    certificate = load_pool(path)
    metadata = certificate['source_metadata']
    support = ROOT / certificate['support_file']
    expected_dataset = dataset + ('_ind' if scenario == 'inductive' else '')
    if (metadata['dataset'], metadata['split']) != (expected_dataset, split):
        raise RuntimeError('Candidate scene or split changed')
    if sha(support) != certificate['support_sha256'] or any(certificate['isolation_counts'].values()):
        raise RuntimeError('Support isolation failed')
    if sha(path / 'candidates.npz') != certificate['candidate_sha256']:
        raise RuntimeError('Frozen candidates changed')
    with np.load(path / 'candidates.npz', allow_pickle=False) as data:
        arrays = {name: data[name].copy() for name in data.files}
    remap = np.asarray([relations.index(r) for r in metadata['relations']], np.int32)
    rows = arrays['triples'].copy()
    rows[:, 2] = remap[rows[:, 2]]
    return certificate, arrays, rows


class Evaluation:
    def __init__(self, dataset, scenario, split, relations):
        cert, self.arrays, rows = candidates(dataset, scenario, split, relations)
        meta = cert['source_metadata']
        self.certificate = cert
        self.graph = PathGraph(meta['dataset'], meta['entities'], relations)
        self.rows, self.inverse = np.unique(rows, axis=0, return_inverse=True)
        self.samples = None
        self.eligible = None

    def sampled_paths(self, root, side):
        paths = self.graph.paths(int(root))
        if len(paths) < 3:
            return None
        rng = random.Random(SEED * 10000019 + 2 * int(root) + side)
        return np.asarray([rng.sample(paths, 3) for _ in range(SAMPLE_ROUNDS)], np.int32)

    def prepare(self, progress):
        if self.samples is not None:
            return
        indices = np.unique(self.rows[:, :2])
        self.samples = np.full((2, len(self.graph.entities), SAMPLE_ROUNDS, 3, PATH_LENGTH),
                               self.graph.padding, np.int32)
        self.eligible = np.zeros(len(self.graph.entities), bool)
        for number, root in enumerate(indices):
            first = self.sampled_paths(root, 0)
            if first is not None:
                self.samples[:, root] = first, self.sampled_paths(root, 1)
                self.eligible[root] = True
            if (number + 1) % 500 == 0:
                progress(number + 1, len(indices), 'paths')

    def score(self, model_parts, progress, limit=None):
        model, tower, dense, embedding = model_parts
        if limit is not None:
            result = []
            for head, tail, r in self.rows[:limit]:
                left, right = self.sampled_paths(head, 0), self.sampled_paths(tail, 1)
                if left is None or right is None:
                    result.append(0.)
                    continue
                ids = np.full((SAMPLE_ROUNDS, 1), 2 * r, np.int32)
                direct = model([*left.transpose(1, 0, 2), *right.transpose(1, 0, 2), ids], training=False)
                a = tower(list(left.transpose(1, 0, 2)), training=False)
                b = tower(list(right.transpose(1, 0, 2)), training=False)
                candidate = tf.math.l2_normalize(dense(tf.concat((a, b), axis=-1)), axis=-1)
                query = tf.math.l2_normalize(tf.reduce_sum(embedding(ids), axis=1), axis=-1)
                tf.debugging.assert_near(direct[:, 0], tf.reduce_sum(candidate * query, axis=1), atol=1e-6)
                result.append(float(tf.reduce_mean(direct)))
            return np.asarray(result)
        self.prepare(progress)
        values = np.zeros(len(self.rows), np.float64)
        n = len(self.graph.entities)
        tower_vectors = np.empty((2, n, SAMPLE_ROUNDS, 900), np.float32)
        active = np.flatnonzero(self.eligible)
        for side in (0, 1):
            for start in range(0, len(active), 128):
                ids = active[start:start + 128]
                paths = self.samples[side, ids].reshape(-1, 3, PATH_LENGTH)
                encoded = tower(list(paths.transpose(1, 0, 2)), training=False).numpy()
                tower_vectors[side, ids] = encoded.reshape(len(ids), SAMPLE_ROUNDS, -1)
        usable = np.flatnonzero(self.eligible[self.rows[:, 0]] & self.eligible[self.rows[:, 1]])
        for start in range(0, len(usable), 256):
            indices = usable[start:start + 256]
            head, tail, rel = self.rows[indices].T
            stacked = tf.concat((tower_vectors[0, head], tower_vectors[1, tail]), axis=-1)
            candidate = tf.math.l2_normalize(dense(stacked), axis=-1)
            query = tf.math.l2_normalize(embedding(2 * rel), axis=-1)
            values[indices] = tf.reduce_mean(tf.reduce_sum(candidate * query[:, None], axis=-1), axis=-1).numpy()
            if start and start % (256 * 30) == 0:
                progress(start, len(usable), 'scores')
        return values[self.inverse]

    def archive(self, target, values):
        pos, neg = (self.arrays[k] for k in ('binary_positive_indices', 'binary_negative_indices'))
        temp = target.with_name(target.name + '.tmp.npz')
        np.savez_compressed(temp, raw_scores=values, input_indices=self.inverse, offsets=self.arrays['offsets'],
                            source_indices=np.asarray(self.certificate['source_metadata']['source_indices']),
                            binary_positive_indices=pos, binary_negative_indices=neg,
                            binary_labels=np.r_[np.ones(len(pos)), np.zeros(len(neg))])
        temp.replace(target)
        result = calculate(target, 8)
        rounded = np.round(values, 8)
        ranks = [1 + (scores > scores[0]).sum() + .5 * ((scores == scores[0]).sum() - 1)
                 for scores in np.split(rounded, self.arrays['offsets'][1:-1])]
        if abs(np.mean(1 / np.asarray(ranks)) - result['metrics']['MRR']) > 1e-12:
            raise RuntimeError('Independent MRR verification disagreed')
        result.update(raw_scores_sha256=sha(target), candidate_sha256=self.certificate['candidate_sha256'],
                      independent_metrics_agree=True)
        return result


def run(dataset, smoke=False):
    EPOCHS, _ = schedule("SiaILP",dataset)
    devices = tf.config.list_physical_devices('GPU')
    if len(devices) != 1:
        raise RuntimeError('One assigned GPU is required for the SiaILP worker')
    tf.config.experimental.set_memory_growth(devices[0], True)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    keras.utils.set_random_seed(SEED)
    run_dir = WORK / 'SiaILP' / dataset
    destination = RESULT/'SiaILP' / dataset
    def progress(stage, **fields):
        value = dict(stage=stage, method='SiaILP', dataset=dataset, pid=os.getpid(), updated=time.time(), **fields)
        if not smoke:
            atomic_json(run_dir / 'progress.json', value)
        print(json.dumps(value), flush=True)
    raw = read_triples(ROOT / 'data' / dataset / 'train.txt')
    entities = sorted({entity for h, _, t in raw for entity in (h, t)})
    relations = sorted({r for _, r, _ in raw})
    graph = PathGraph(dataset, entities, relations)
    model_parts = original_model(len(relations))
    model = model_parts[0]
    config = dict(
        method='SiaILP', reporting_label='SiaILP solo', dataset=dataset, source='https://github.com/canlinzhang/SiaILP',
        source_commit='8e7060937da53b7fe9a139305d356d5ea92ecebf', official_train_sha256=sha(SOURCE),
        adapter_sha256=sha(Path(__file__)), epochs=EPOCHS, batch_size=32, train_path_sampling_rounds=SAMPLE_ROUNDS,
        path_lengths=[1, 2, 3], similarity='Released cosine head and binary cross-entropy',
        seeds=SEED, tensorflow=tf.__version__, protocol_sha256=sha(BASE / 'inputs/protocol_manifest.json'),
        train_support_sha256=sha(ROOT / 'data' / dataset / 'train.txt'),
        adaptation=[
            'Released solo Keras architecture and schedule. TRAIN-only vocabulary and typed path graph.',
            'Standard CUDA Adam updates with XLA compilation disabled.',
            'TRAIN-known filtered relation/head/tail corruptions in the released 3-positive/3-negative ratio.',
            'Ten predeclared deterministic path draws per endpoint and role; reuse exactly shared tower outputs.',
            'Retain all candidate occurrences; fewer than three paths at either endpoint gives the released zero score.',
        ],
    )
    if not smoke:
        freeze(run_dir / 'configuration.json', config)
        freeze(destination / 'parameters.json', dict(total_parameters=model.count_params(),
            trainable_parameters=int(sum(np.prod(w.shape) for w in model.trainable_weights)), configuration=config))
    if PHASE == "test":
        for scene in SCENES_TEST:
            output = destination / scene
            if (output / 'metrics.json').is_file():
                continue
            began = time.monotonic()
            from settings import selected as load_selection
            choice = load_selection(output)
            model.load_weights(str(ROOT / choice['model_file']))
            evaluation = Evaluation(dataset, scene, 'test', relations)
            scores = evaluation.score(model_parts, lambda n, total, operation: progress(
                'test', scenario=scene, completed=n, total=total, operation=operation))
            report = evaluation.archive(output / 'raw_scores.npz', scores)
            report.update(method='SiaILP', dataset=dataset, scenario=scene, split='test',
                          model_sha256=choice['model_sha256'], selected_epoch=choice['selected_epoch'],
                          TEST_used_for_selection=False, frozen_selection_sha256=sha(output / 'frozen_selection.json'))
            atomic_json(output / 'metrics.json', report)
            progress('TEST_complete', scenario=scene, metrics=report['metrics'], elapsed_seconds=time.monotonic() - began)
        progress('complete')
    
    
        return
    train_path = run_dir / 'training_inputs.npz'
    if not smoke and train_path.is_file():
        with np.load(train_path, allow_pickle=False) as data:
            x, r, y = (data[k].copy() for k in ('channels', 'relation', 'label'))
    else:
        x, r, y = training_arrays(graph, len(relations), progress, smoke)
        if not smoke:
            temp = run_dir / 'training_inputs.tmp.npz'
            np.savez_compressed(temp, channels=x, relation=r, label=y)
            temp.replace(train_path)
    if smoke:
        values = model.train_on_batch([*x[:32].transpose(1, 0, 2), r[:32]], y[:32], return_dict=True)
        summaries = {}
        for scene in SCENES:
            evaluation = Evaluation(dataset, scene, 'valid', relations)
            scores = evaluation.score(model_parts, None, limit=16)
            assert len(scores) == 16 and np.isfinite(scores).all()
            summaries[scene] = dict(checked=len(scores), candidate_sha256=evaluation.certificate['candidate_sha256'])
        progress('actual_TRAIN_GPU_and_VALID_smoke_passed', loss=float(values['loss']), validation=summaries,
                 trainable_parameters=model.count_params(),
                 cuda_peak_mib=tf.config.experimental.get_memory_info('GPU:0')['peak'] / 2**20)
        return

    valid = {scene: Evaluation(dataset, scene, 'valid', relations) for scene in SCENES}
    latest = run_dir / 'training_state.json'
    checkpoint = tf.train.Checkpoint(model=model, optimizer=model.optimizer)
    checkpoints = tf.train.CheckpointManager(checkpoint, str(run_dir / 'latest'), max_to_keep=2)
    state = dict(epoch=0, needs_VALID=False, selected={})
    if latest.is_file():
        state = json.loads(latest.read_text())
        checkpoint.restore(state['checkpoint']).expect_partial()
    start = state['epoch'] + (not state['needs_VALID'])
    for epoch in range(start, EPOCHS + 1):
        if not state['needs_VALID']:
            began = time.monotonic()
            keras.utils.set_random_seed(SEED + epoch)
            order = np.random.default_rng(SEED + epoch).permutation(len(y))
            model.make_train_function(force=True)
            history = model.fit([*x[order].transpose(1, 0, 2), r[order]], y[order], batch_size=32, shuffle=False,
                                epochs=1, verbose=2)
            state.update(epoch=epoch, needs_VALID=True, checkpoint=checkpoints.save(checkpoint_number=epoch))
            atomic_json(latest, state)
            progress('training_epoch_complete', epoch=epoch, epochs=EPOCHS, loss=float(history.history['loss'][-1]),
                     seconds=time.monotonic() - began)
        for scene in SCENES:
            began = time.monotonic()
            evaluation = valid[scene]
            scores = evaluation.score(model_parts, lambda n, total, operation: progress(
                'validation', epoch=epoch, scenario=scene, completed=n, total=total, operation=operation))
            report = evaluation.archive(run_dir / f'valid-{scene}-epoch{epoch:03}.npz', scores)
            r_mrr = report['metrics']['MRR']
            if r_mrr > state['selected'].get(scene, {}).get('MRR', -1.):
                weights = run_dir / f'selected-{scene}-{epoch:03}.weights.h5'
                model.save_weights(str(weights))
                state['selected'][scene] = dict(MRR=r_mrr, epoch=epoch, model=str(weights),
                                                model_sha256=sha(weights), validation=report)
            progress('VALID', scenario=scene, epoch=epoch, metrics=report['metrics'],
                     elapsed_seconds=time.monotonic() - began)
        state['needs_VALID'] = False
        atomic_json(latest, state)
    for scene in SCENES:
        selected = state['selected'][scene]
        weights = Path(selected['model'])
        if sha(weights) != selected['model_sha256']:
            raise RuntimeError('Selected SiaILP weights changed')
        freeze(destination / scene / 'frozen_selection.json', dict(
            method='SiaILP', dataset=dataset, scenario=scene, model_file=str(weights.relative_to(ROOT)),
            model_sha256=selected['model_sha256'], selected_epoch=selected['epoch'], TEST_used_for_selection=False,
            selection='VALID MRR then earlier epoch', validation_metrics=selected['validation'], configuration=config,
        ))
