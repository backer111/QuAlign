"""Three-hop TRAIN-derived DRNL graphs for the author's three-hop architectures."""

from collections import OrderedDict
import hashlib
import json
import pickle
import struct

import dgl
import lmdb
import numpy as np
import scipy.sparse as sp
import torch

from common_protocol import BASE, ROOT, sha
from controlled.protocol import read_triples
from roughsets.evaluate_inductive import node_label_new, prepare_features

HOP = 3


class PortableHop3:
    def __init__(self, dataset, entities, relations, purpose, use_neighbor_relations=False):
        path = ROOT / 'data' / dataset / 'train.txt'
        self.dataset = dataset
        nodes = {name: index for index, name in enumerate(entities)}
        rels = {name: index for index, name in enumerate(relations)}
        self.encoded = np.asarray([(nodes[a], nodes[b], rels[r]) for a, r, b in read_triples(path)], np.int32)
        n = len(nodes)
        source, target, relation = self.encoded.T
        order = np.lexsort((relation, target, source))
        self.support = dgl.graph((source[order].astype(np.int64), target[order].astype(np.int64)), num_nodes=n)
        self.support.edata['type'] = torch.from_numpy(relation[order].astype(np.int64))
        matrix = sp.csr_matrix((np.ones(len(source), bool), (source, target)), shape=(n, n), dtype=bool)
        self.adj = matrix.maximum(matrix.T).tocsr()
        self.cache = OrderedDict()
        self.neighborhoods = {}
        key = hashlib.sha256(
            json.dumps(['DRNL-hop3-v1', dataset, sha(path), entities, relations, purpose]).encode()
        ).hexdigest()
        folder = BASE / 'inputs/portable_graph_cache' / key
        folder.mkdir(parents=True, exist_ok=True)
        self.store = lmdb.open(str(folder), map_size=8 * 1024 ** 3, max_readers=64, readahead=False)
        self.semantic = self.neighbor_bags(n, len(relations)) if use_neighbor_relations else {}

    def neighbor_bags(self, n, relation_count):
        bag = ({}, {})
        for h, t, r in self.encoded:
            bag[0].setdefault(int(h), []).append(int(r))
            bag[1].setdefault(int(t), []).append(int(r))
        rng = np.random.RandomState(2026)
        values = {}
        for key, groups in zip(('out_nei_rels', 'in_nei_rels'), bag):
            width = max(1, int(np.percentile([len(x) for x in groups.values()], 75)))
            matrix = np.full((n, width), relation_count, np.int64)
            for node, entries in groups.items():
                chosen = rng.choice(entries, width) if len(entries) > width else entries
                matrix[node, :len(chosen)] = chosen
            values[key] = matrix
        return values

    def neighborhood(self, node):
        if node not in self.neighborhoods:
            seen, frontier = {node}, {node}
            for _ in range(HOP):
                frontier = {int(t) for a in frontier
                            for t in self.adj.indices[self.adj.indptr[a]:self.adj.indptr[a + 1]]} - seen
                seen.update(frontier)
            self.neighborhoods[node] = frozenset(seen)
        return self.neighborhoods[node]

    def extract(self, head, tail, relation):
        nodes = [head, tail] + sorted((self.neighborhood(head) & self.neighborhood(tail)) - {head, tail})
        labels, keep = node_label_new(self.adj[nodes, :][:, nodes], max_distance=HOP)
        nodes = np.asarray(nodes, dtype=np.int64)[keep]
        labels = labels[keep].astype(np.int32)
        if head == tail:
            # A self-query still has separate head and tail roles.
            reverse = {node: [] for node in nodes.tolist()}
            for i, node in enumerate(nodes):
                reverse[node].append(i)
            original = dgl.node_subgraph(self.support, torch.as_tensor(sorted(reverse)))
            hs, ts = original.edges()
            indices = original.ndata[dgl.NID].numpy()
            types = self.support.edata['type'][original.edata[dgl.EID]].tolist()
            edges = [(a, b, r) for h, t, r in zip(hs.tolist(), ts.tolist(), types)
                     for a in reverse[indices[h]] for b in reverse[indices[t]]]
            source, target, edge_relation = (np.asarray(x, dtype=np.int32) for x in zip(*edges)) if edges else (
                np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.int32))
        else:
            graph = dgl.node_subgraph(self.support, torch.from_numpy(nodes))
            if not np.array_equal(graph.ndata[dgl.NID].numpy(), nodes):
                raise RuntimeError('DGL changed root or node order')
            source, target = (x.numpy().astype(np.int32) for x in graph.edges())
            edge_relation = self.support.edata['type'][graph.edata[dgl.EID]].numpy().astype(np.int32)
        if not np.any((source == 0) & (target == 1) & (edge_relation == relation)):
            source = np.append(source, np.int32(0))
            target = np.append(target, np.int32(1))
            edge_relation = np.append(edge_relation, np.int32(relation))
        return (source, target, edge_relation, labels, nodes)

    def graph(self, row, need_identity=False):
        head, tail, rel = map(int, row)
        key = struct.pack('<iii', head, tail, rel)
        if key not in self.cache:
            with self.store.begin() as reader:
                payload = reader.get(key)
            if payload is None:
                payload = pickle.dumps(self.extract(head, tail, rel), protocol=4)
                with self.store.begin(write=True) as writer:
                    writer.put(key, payload, overwrite=False)
            source, target, kinds, labels, nodes = pickle.loads(payload)
            graph = dgl.graph((source.astype(np.int64), target.astype(np.int64)), num_nodes=len(nodes))
            graph.edata['type'] = torch.from_numpy(kinds.astype(np.int64))
            graph.edata['label'] = torch.full((len(kinds),), rel, dtype=torch.long)
            prepare_features(graph, labels, np.asarray([HOP, HOP]))
            graph.ndata['r_label'] = torch.full((len(nodes),), rel, dtype=torch.long)
            features = {name: values[nodes] for name, values in self.semantic.items()}
            for name, matrix in features.items():
                graph.ndata[name] = torch.from_numpy(matrix)
            signature = hashlib.sha256(pickle.dumps((source, target, kinds, labels, rel, features), protocol=4))
            self.cache[key] = (graph, signature.hexdigest())
            if len(self.cache) > 1024:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(key)
        cached = self.cache[key]
        return cached if need_identity else cached[0]

    def close(self):
        self.cache.clear()
        self.neighborhoods.clear()
        self.store.close()
