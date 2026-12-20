"""LogCo with a persistent CNN and differentiable joint loss (paper Sec. 3.3–3.4)."""

from collections import OrderedDict
import importlib
from pathlib import Path
import sys
import types

import dgl
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common_protocol import ROOT, sha
from portable_graph_context import PortableContext

REPO = ROOT / 'baselines/upstream/LogCo'


def directed_paths(graph, target_relation, max_length):
    source, destination = graph.edges()
    adj = [{} for _ in range(graph.num_nodes())]
    for start, stop, relation in zip(source.tolist(), destination.tolist(), graph.edata['type'].tolist()):
        adj[start].setdefault(stop, []).append(relation)
    paths = [(r,) for r in adj[0].get(1, ()) if r != target_relation]
    for u, first in adj[0].items():
        if u in (0, 1):
            continue
        paths.extend((a, b) for a in first for b in adj[u].get(1, ()))
        if max_length == 3:
            for v, second in adj[u].items():
                if v in (0, 1, u):
                    continue
                paths.extend((a, b, c) for a in first for b in second for c in adj[v].get(1, ()))
    return tuple(paths)


class LogCoContext:
    def __init__(self, dataset, entities, relations, purpose, max_length):
        self.max_length = max_length
        self.graph_context = PortableContext(dataset, entities, relations,
                                             cache_name=f'logco-{max_length}-{purpose}')
        self.paths = OrderedDict()

    def get(self, row):
        graph, signature = self.graph_context.graph(row, need_identity=True)
        relation = int(row[2])
        if signature in self.paths:
            paths = self.paths[signature]
            self.paths.move_to_end(signature)
        else:
            paths = directed_paths(graph, relation, self.max_length)
            self.paths[signature] = paths
            if len(self.paths) > 4096:
                self.paths.popitem(last=False)
        return (graph, paths, relation), signature

    def close(self):
        self.paths.clear()
        self.graph_context.close()


class LogCoModel(nn.Module):
    def __init__(self, relations):
        super().__init__()
        package = types.ModuleType('official_logco')
        package.__path__ = [str(REPO / 'model')]
        sys.modules[package.__name__] = package
        module = importlib.import_module('official_logco.dgl.graph_classifier')
        self.device = torch.device('cuda')
        options = types.SimpleNamespace(max_label_value=[2, 2], num_rels=len(relations),
                                        aug_num_rels=len(relations), inp_dim=6, emb_dim=32, rel_emb_dim=32,
                                        attn_rel_emb_dim=32, num_bases=4, num_gcn_layers=3,
                                        dropout=0., edge_dropout=.5, gnn_agg_type='sum', has_attn=True,
                                        self_attn=True, add_ht_emb=True, add_pt_emb=True, device=self.device)
        self.classifier = module.GraphClassifier(options, {r: i for i, r in enumerate(relations)})
        self.path_conv = nn.Conv1d(32, 32, kernel_size=2)

    def encode(self, path_groups, targets):
        lengths = {1: ([], []), 2: ([], []), 3: ([], [])}
        for group, paths in enumerate(path_groups):
            for path in paths:
                lengths[len(path)][0].append(path)
                lengths[len(path)][1].append(group)
        representations = []
        group_ids = []
        for length, (paths, groups) in lengths.items():
            if not paths:
                continue
            inputs = self.classifier.rel_emb(torch.as_tensor(paths, device=self.device))
            encoded = inputs.squeeze(1) if length == 1 else self.path_conv(inputs.transpose(1, 2)).sum(dim=2)
            representations.append(encoded)
            group_ids.extend(groups)
        if not representations:
            return targets.new_zeros(targets.shape)
        representations = torch.cat(representations)
        groups = torch.as_tensor(group_ids, device=self.device)
        similarities = (representations * targets[groups]).sum(dim=1)
        group_max = targets.new_full((len(targets),), -torch.inf)
        group_max.scatter_reduce_(0, groups, similarities.detach(), 'amax', include_self=True)
        weights = (similarities - group_max[groups]).exp()
        norm = targets.new_zeros((len(targets),)).index_add_(0, groups, weights)
        scaled = representations * (weights / norm[groups]).unsqueeze(1)
        return targets.new_zeros(targets.shape).index_add_(0, groups, scaled)

    def score(self, features, path_groups=None):
        graphs, paths, relations = zip(*features)
        rel_ids = torch.as_tensor(relations, device=self.device)
        target = self.classifier.rel_emb(rel_ids)
        aggregate = self.encode(paths if path_groups is None else path_groups, target)
        batch = dgl.batch(graphs).to(self.device)
        scores = self.classifier((batch, rel_ids), aggregate).reshape(-1)
        return scores, aggregate, rel_ids, target


class LogCoRecipe:
    epochs = 50
    batch_size = 16
    eval_batch_size = 64

    def __init__(self, relations, max_path_length):
        self.method = f'LogCo-Lmax{max_path_length}'
        self.max_path_length = max_path_length
        self.relations = relations
        self.model = LogCoModel(relations).cuda()
        self.config = dict(source='https://github.com/pyd418/LogCo',
                           source_commit='7b6b5795cac46a5ff7c781f93d03c741f48ced71',
                           paper='https://aclanthology.org/2022.emnlp-main.286/',
                           source_hashes={path.relative_to(REPO).as_posix(): sha(path) for path in (
                               REPO / 'model/dgl/graph_classifier.py', REPO / 'model/dgl/layers_new.py',
                               REPO / 'model/dgl/rgcn_model.py', REPO / 'relational_path/path_process.py',
                               REPO / 'managers/trainer.py')},
                           graph_context_sha256=sha(Path(__file__).with_name('portable_graph_context.py')),
                           epochs=self.epochs, batch_size=self.batch_size, eval_batch_size=self.eval_batch_size,
                           margin=10., lr=.001, weight_decay=.0005, optimizer='Adam', lambda_path_contrast=1.,
                           lambda_relation_classification=1., max_path_length=max_path_length, hidden_dim=32,
                           num_gcn_layers=3, trainable_path_encoder='width-two Conv1d; reused at inference',
                           reporting_label='LogCo (release fixes, matched protocol)',
                           runtime=dict(dgl=dgl.__version__, torch=torch.__version__),
                           adapter_changes=[
                               'Official GNN and scoring head with QRT two-hop subgraphs',
                               'Registered the paper’s shared path CNN, replacing the demo’s freshly randomized kernel and detached paths',
                               'Equation 11 paired margin, Equation 12 stable two-logit contrast, Equation 13 relation cross-entropy',
                               'Exclude the candidate edge from factual paths. Empty path inputs use a zero aggregate and no auxiliary loss.',
                               'One relation corruption per available positive path, excluding factual positive paths',
                           ])

    def optimizer(self):
        return torch.optim.Adam(self.model.parameters(), lr=.001, weight_decay=.0005)

    def context(self, dataset, entities, purpose):
        return LogCoContext(dataset, entities, self.relations, purpose, self.max_path_length)

    def predict(self, features, training):
        return self.model.score(features)[0]

    def corrupt(self, groups):
        corrupted = []
        count = len(self.relations)
        for paths in groups:
            known = set(paths)
            negatives = []
            for path in paths:
                choices = []
                for position in np.random.permutation(len(path)):
                    for relation in np.random.permutation(count):
                        if relation != path[position]:
                            candidate = path[:position] + (int(relation),) + path[position + 1:]
                            if candidate not in known:
                                choices.append(candidate)
                                break
                    if choices:
                        break
                negatives.extend(choices)
            corrupted.append(tuple(negatives))
        return corrupted

    def loss(self, positive, negative):
        pos_score, paths, rel_ids, target = self.model.score(positive)
        neg_score = self.model.score(negative)[0]
        margin = (10. + neg_score - pos_score).clamp_min(0).sum()
        positive_groups = [feature[1] for feature in positive]
        observed = torch.as_tensor([bool(group) for group in positive_groups], device=target.device)
        if not observed.any():
            return margin
        corrupted = self.corrupt(positive_groups)
        contrastive = torch.as_tensor([bool(group) for group in corrupted], device=target.device)
        negative_paths = self.model.encode(corrupted, target)
        cross_entropy = F.cross_entropy(paths[observed] @ self.model.classifier.rel_emb.weight.T,
                                        rel_ids[observed], reduction='sum')
        pos_dot = (paths * target).sum(dim=1)
        neg_dot = (negative_paths * target).sum(dim=1)
        contrast = F.softplus((neg_dot - pos_dot)[contrastive]).sum()
        return margin + cross_entropy + contrast

    def check_equivalence(self, features):
        # Check an actual relation from TRAIN plus paths of both kernel widths.
        target = self.model.classifier.rel_emb(torch.as_tensor([features[0][2]], device='cuda'))
        relation = features[0][2]
        other = (relation + 1) % len(self.relations)
        paths = [(relation,), (relation, other)]
        if self.max_path_length == 3:
            paths.append((other, relation, other))
        vectorized = self.model.encode([paths], target)
        embeddings = []
        for path in paths:
            tokens = self.model.classifier.rel_emb(torch.as_tensor(path, device='cuda'))
            vector = tokens[0] if len(path) == 1 else self.model.path_conv(tokens.T.unsqueeze(0)).sum(dim=2)[0]
            embeddings.append(vector)
        vectors = torch.stack(embeddings)
        expected = (vectors * (vectors @ target.T).softmax(dim=0)).sum(dim=0, keepdim=True)
        torch.testing.assert_close(vectorized, expected, rtol=2e-5, atol=2e-6)
        gradient = torch.autograd.grad(vectorized.square().sum(), self.model.path_conv.weight)[0]
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
