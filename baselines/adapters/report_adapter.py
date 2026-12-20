"""REPORT's official transformer with QRT's train-only, matched evaluation inputs."""

from collections import Counter
from functools import lru_cache
import hashlib
import importlib
import pickle
import random
import struct
import sys
import types
from pathlib import Path

import lmdb
import numpy as np
import torch

from common_protocol import BASE, ROOT, sha
from controlled.protocol import read_triples

REPO = ROOT / 'baselines/upstream/REPORT'
MAX_PATH = 4
PATH_SAMPLE = 300


def transformer_class():
    package = types.ModuleType('official_report')
    package.__path__ = [str(REPO / 'model')]
    sys.modules[package.__name__] = package
    for name in ('graph_encoder', 'gran_model'):
        source = REPO / 'model' / f'{name}.py'
        module = types.ModuleType(f'official_report.{name}')
        module.__package__ = 'official_report'
        module.__file__ = str(source)
        sys.modules[module.__name__] = module
        text = source.read_text()
        if name == 'graph_encoder':
            assert text.count('get_local') == 2 and '#@get_local' in text
            text = text.replace('from visualizer import get_local\n', '')
        else:
            text = text.replace('from model.graph_encoder import encoder', 'from .graph_encoder import encoder')
        exec(compile(text, str(source), 'exec'), module.__dict__)
    return importlib.import_module('official_report.gran_model').HierarchyTransformer


class ReportContext:
    def __init__(self, dataset, entities, relations, purpose):
        entity_ids = {entity: index for index, entity in enumerate(entities)}
        relation_ids = {relation: 6 + 2 * index for index, relation in enumerate(relations)}
        source = ROOT / 'data' / dataset / 'train.txt'
        self.adj = [dict() for _ in entities]
        self.contexts = [Counter() for _ in entities]
        for head, relation, tail in read_triples(source):
            h, t, token = entity_ids[head], entity_ids[tail], relation_ids[relation]
            self.adj[h].setdefault(t, []).append(token)
            self.adj[t].setdefault(h, []).append(token ^ 1)
            self.contexts[h][token] += 1
            self.contexts[t][token ^ 1] += 1
        identifier = hashlib.sha256(pickle.dumps((dataset, entities, relations, purpose, sha(source),
                                                  'report-bidirectional-simple-paths-v1'))).hexdigest()
        folder = BASE / 'inputs/report_features' / identifier
        folder.mkdir(parents=True, exist_ok=True)
        self.store = lmdb.open(str(folder), map_size=8 * 1024**3, lock=True, readahead=False,
                               sync=False, metasync=False)
        self.remember = lru_cache(maxsize=2048)(self._get)
        self.two_hops = lru_cache(maxsize=32)(self._two_hops)

    def _two_hops(self, endpoint):
        result = {}
        for middle, outgoing in self.adj[endpoint].items():
            if middle == endpoint:
                continue
            for target, incoming in self.adj[middle].items():
                if target in (endpoint, middle):
                    continue
                result.setdefault(target, []).append((middle, outgoing, incoming))
        return result

    def paths(self, h, t, r):
        if h == t:
            return ()
        paths = {(token,) for token in self.adj[h].get(t, ()) if token != r}
        from_head, from_tail = self.two_hops(h), self.two_hops(t)
        for _, first, second in from_head.get(t, ()):
            paths.update((a, b) for a in first for b in second)
        for middle in from_head.keys() & self.adj[t].keys():
            if middle == t:
                continue
            for left, first, second in from_head[middle]:
                if left != t:
                    paths.update((a, b, c ^ 1) for a in first for b in second for c in self.adj[t][middle])
        for middle in from_head.keys() & from_tail.keys():
            for left, first, second in from_head[middle]:
                if left == t:
                    continue
                for right, fourth, third in from_tail[middle]:
                    if right == h or right == left:
                        continue
                    paths.update((a, b, c ^ 1, d ^ 1) for a in first for b in second for c in third for d in fourth)
        return tuple(sorted(paths))

    def _get(self, h, t, relation):
        query = struct.pack('<iii', h, t, relation)
        with self.store.begin() as txn:
            raw = txn.get(query)
        if raw is None:
            token = 6 + 2 * relation
            has_edge = token in self.adj[h].get(t, ())
            head = tuple(sorted(r for r, count in self.contexts[h].items() if count > int(has_edge and r == token)))
            tail = tuple(sorted(r for r, count in self.contexts[t].items() if count > int(has_edge and r == (token ^ 1))))
            raw = pickle.dumps((token, head, tail, self.paths(h, t, token)), protocol=4)
            with self.store.begin(write=True) as txn:
                txn.put(query, raw)
        feature = pickle.loads(raw)
        return feature, hashlib.sha256(raw).digest()

    def get(self, row):
        return self.remember(*map(int, row))

    def close(self):
        self.remember.cache_clear()
        self.two_hops.cache_clear()
        self.store.close()


class ReportRecipe:
    method = 'REPORT'
    epochs = 50
    patience = 15
    batch_size = 128
    eval_batch_size = 128
    filter_empty_train_paths = True

    def __init__(self, relations):
        self.relations = relations
        self.device = torch.device('cuda')
        architecture = dict(path_transformer_layers=2, overall_transformer_layers=1, num_attention_heads=4,
                            embedding_size=64, intermediate_size=128, hidden_dropout_prob=.4,
                            path_attention_dropout_prob=0., overall_attention_dropout_prob=0.,
                            vocab_relation_size=2 * (len(relations) + 3), max_path_len=MAX_PATH,
                            sample_path=PATH_SAMPLE, max_num_path=10000, soft_label=1., batch_size=self.batch_size,
                            margin=10., max_rel_context=50, casual_path=False, encode_ent_pair=False)
        self.model = transformer_class()(architecture, self.device).cuda()
        self.config = dict(source='https://github.com/JiaangL/REPORT',
                           source_commit='05fac02df3adaad234245dd3fd25aca791c58f73',
                           source_hashes={f'model/{name}': sha(REPO / 'model' / name)
                                          for name in ('gran_model.py', 'graph_encoder.py')},
                           epochs=self.epochs, patience=self.patience, batch_size=self.batch_size,
                           eval_batch_size=self.eval_batch_size, optimizer='AdamW', lr=.001,
                           weight_decay=.01, optimizer_epsilon=1e-6, warmup_epochs=5,
                           architecture=architecture, training_filters_empty_path_positives=True,
                           held_out_candidates_never_filtered_by_path_presence=True,
                           adapter_changes=[
                               'TRAIN-only bidirectional paths up to four edges, within the union of each endpoint’s two-hop neighborhood',
                               'Explicit target removal from path features and endpoint relation bags',
                               'Original train-positive path filter; all frozen VALID and TEST examples scored',
                               'Remove masked-only padding columns per batch; verified against upstream full padding in eval mode',
                               'Deterministic evaluation path sampling for groups with over 300 unique paths',
                               'Import official model under a private namespace and remove inactive visualization import',
                           ])

    def context(self, dataset, entities, purpose):
        return ReportContext(dataset, entities, self.relations, purpose)

    def optimizer(self):
        return torch.optim.AdamW(self.model.parameters(), lr=.001, eps=1e-6, weight_decay=.01)

    def lr_scheduler(self, optimizer):
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: max(0, min((epoch + 1) / 5, (49 - epoch) / 45)))

    def usable_training_positive(self, feature):
        return bool(feature[3])

    def as_batch(self, features, training, full_padding=False):
        relations, heads, tails, all_paths = zip(*features)
        chosen = []
        for paths in all_paths:
            if len(paths) > PATH_SAMPLE:
                chooser = random if training else random.Random(2026)
                paths = chooser.sample(paths, PATH_SAMPLE)
            chosen.append(paths)
        counts = [len(paths) for paths in chosen]
        width = PATH_SAMPLE if full_padding else max(counts)
        path_tokens = [[[4] + list(path) + [0] * (MAX_PATH - len(path)) for path in paths] for paths in chosen]
        masks = [[[1] * (1 + len(path)) + [0] * (MAX_PATH - len(path)) for path in paths] for paths in chosen]
        overall = [[1] * (4 + count) + [0] * (width - count) for count in counts]
        return list(relations), list(map(list, heads)), list(map(list, tails)), path_tokens, counts, masks, overall

    def predict(self, features, training, full_padding=False):
        batch = self.as_batch(features, training, full_padding=full_padding)
        original = self.model._max_num_path
        self.model._max_num_path = len(batch[-1][0]) - 4
        try:
            return self.model(batch, self.device)
        finally:
            self.model._max_num_path = original

    def loss(self, positive, negative):
        return self.model.get_bce_loss(self.predict(positive, training=True),
                                       self.predict(negative, training=True), self.device)

    @torch.no_grad()
    def check_equivalence(self, features):
        self.model.eval()
        torch.testing.assert_close(self.predict(features, training=False),
                                   self.predict(features, training=False, full_padding=True), rtol=2e-5, atol=2e-6)
