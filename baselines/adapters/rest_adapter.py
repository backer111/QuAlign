"""NeurIPS REST with the released per-split architecture and QRT train-only supports."""

from collections import OrderedDict
import hashlib
import importlib
import json
from pathlib import Path
import re
import sys
import types

import dgl
import numpy as np
import torch
from torch import nn

from common_protocol import ROOT, sha
from portable_context_hop3 import PortableHop3

REPO = ROOT / 'baselines/upstream/REST/GNN'
DEVICE = torch.device('cuda:0')
PACKAGE = 'rest_official'


def released_model():
    model_root = REPO / 'model'
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(model_root)]
    sys.modules[package.__name__] = package
    for name in ('pna_utils', 'message', 'update', 'aggregate', 'CGNN'):
        source = model_root / f'{name}.py'
        module = types.ModuleType(f'{PACKAGE}.{name}')
        module.__package__ = PACKAGE
        module.__file__ = str(source)
        sys.modules[module.__name__] = module
        code = re.sub(r'^from model\.', f'from {PACKAGE}.', source.read_text(), flags=re.M)
        code = re.sub(r'^(import ipdb|from turtle import forward)\s*$', '', code, flags=re.M)
        if name == 'update':
            code = code.replace('        torch.cuda.empty_cache()\n', '')
        if name == 'CGNN':
            old = 'equery = equery[torch.cat([torch.ones(g.batch_num_edges()[i]) * i for i in range(g.batch_num_edges().shape[0])]).long().to(self.params.device)]'
            new = 'equery = torch.repeat_interleave(equery, g.batch_num_edges(), dim=0, output_size=g.num_edges())'
            if old not in code:
                raise RuntimeError('Pinned REST query expansion has changed')
            code = code.replace(old, new)
        exec(compile(code, str(source), 'exec'), module.__dict__)
    return importlib.import_module(f'{PACKAGE}.CGNN').CycleGNN


class RestContext:
    def __init__(self, dataset, entities, relations, purpose, enclosing):
        self.data = PortableHop3(dataset, entities, relations, purpose + '-rest')
        self.enclosing = enclosing
        self.relation_count = len(relations)
        self.memory = OrderedDict()

    def get(self, row):
        head, tail, r = map(int, row)
        key = (head, tail, r)
        if key in self.memory:
            self.memory.move_to_end(key)
            return self.memory[key]
        if head == tail:
            raise RuntimeError('REST source assumes distinct query roots')
        h_hop = self.data.neighborhood(head)
        t_hop = self.data.neighborhood(tail)
        others = (h_hop & t_hop) if self.enclosing else (h_hop | t_hop)
        nodes = [head, tail] + sorted(others - {head, tail})
        subgraph = dgl.node_subgraph(self.data.support, torch.as_tensor(nodes))
        if subgraph.ndata[dgl.NID].tolist() != nodes:
            raise RuntimeError('DGL changed the REST root positions')
        src, dst = subgraph.edges()
        kinds = self.data.support.edata['type'][subgraph.edata[dgl.EID]]
        actual_query = (src == 0) & (dst == 1) & (kinds == r)
        src, dst, kinds = src[~actual_query], dst[~actual_query], kinds[~actual_query]
        new_source = torch.cat((src, dst, torch.tensor([0, 1])))
        new_target = torch.cat((dst, src, torch.tensor([1, 0])))
        new_types = torch.cat((kinds, kinds + self.relation_count, torch.tensor([r, r + self.relation_count])))
        graph = dgl.graph((new_source, new_target), num_nodes=len(nodes))
        graph.edata['type'] = new_types
        mask = torch.zeros(len(new_types), dtype=torch.bool)
        mask[-2:] = True
        graph.edata['target_edge'] = mask
        graph.ndata['degree'] = graph.out_degrees() + 1
        digest = hashlib.sha256(np.asarray([len(nodes)], np.int64).tobytes())
        for data in (new_source, new_target, new_types):
            digest.update(data.numpy().tobytes())
        value = (graph, digest.hexdigest())
        self.memory[key] = value
        if len(self.memory) > 512:
            self.memory.popitem(last=False)
        return value

    def close(self):
        self.memory.clear()
        self.data.close()


class REST:
    method = 'REST'
    hop = 3
    validation_every = 1
    shuffle_training = True
    max_microbatch_edges = 18_000

    def __init__(self, relations, dataset):
        # cuDNN can choose different TF32 kernels when graph batches change size.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        choices = list((REPO / 'main_results').glob(f'{dataset}_*/params.json'))
        if len(choices) != 1:
            raise RuntimeError('No unique official REST hyperparameters for ' + dataset)
        source_config = choices[0]
        self.options = json.loads(source_config.read_text())
        self.options.setdefault('residual', False)
        assert self.options['hop'] == self.hop
        assert not self.options['aug'] and self.options['add_traspose_rels']
        assert self.options['loss'] == 'bce' and self.options['optimizer'] == 'Adam'
        self.epochs = self.options['num_epochs']
        self.batch_size = self.options['batch_size']
        self.eval_batch_size = 32
        self.relations = relations
        source = released_model()
        options = types.SimpleNamespace(**dict(self.options, inp_dim=self.options['emb_dim'],
                                                num_rels=2 * len(relations), device=DEVICE))
        base_relations = {r: i for i, r in enumerate(relations)}
        self.model = source(options, base_relations).to(DEVICE)
        self.loss_function = nn.BCELoss()
        self.config = dict(
            source='https://github.com/smart-lty/REST', source_commit='4230d5c7fd2d61daf3a4d79b497015cf10b17f74',
            paper='https://proceedings.neurips.cc/paper_files/paper/2023/hash/0b06c8673ebb453e5e468f7743d8f54e-Abstract-Conference.html',
            source_hyperparameters=self.options, source_configuration=str(source_config.relative_to(REPO)),
            source_configuration_sha256=sha(source_config),
            source_hashes={path.relative_to(REPO).as_posix(): sha(path) for path in (
                REPO / 'train.py', REPO / 'datasets.py', REPO / 'utils.py',
                *sorted((REPO / 'model').glob('*.py')), REPO / 'managers/trainer.py',
            )},
            context_sha256=sha(Path(__file__).with_name('portable_context_hop3.py')),
            epochs=self.epochs, batch_size=self.batch_size, eval_batch_size=self.eval_batch_size,
            max_microbatch_edges=self.max_microbatch_edges,
            training_seed='2026 shared with the QRT baselines; original repository alone hardcodes 42.',
            adapter_changes=[
                'Released per-split enclosed/union subgraphs and reverse edges; single-source edge initialization.',
                'Always insert exactly two typed target placeholders in consistent order, after removing the matching TRAIN pair.',
                'Equivalent GPU vectorization of per-graph query expansion; original BCE loss on sigmoid probabilities.',
                'Float32 CUDA arithmetic with TF32 disabled; omit CUDA allocator flushes inside every LSTM layer.',
                'Accumulate BCE gradients in edge-bounded microbatches before each official-sized Adam step.',
            ],
            runtime=dict(torch=torch.__version__, dgl=dgl.__version__),
        )

    def context(self, dataset, entities, purpose):
        return RestContext(dataset, entities, self.relations, purpose, self.options['enclosing_sub_graph'])

    def optimizer(self):
        return torch.optim.Adam(self.model.parameters(), self.options['lr'], weight_decay=self.options['l2'])

    def raw(self, features):
        return self.model(dgl.batch(features).to(DEVICE)).reshape(-1)

    def intervals(self, sizes):
        start, edges = 0, 0
        for index, size in enumerate(sizes):
            if index > start and edges + size > self.max_microbatch_edges:
                yield start, index
                start, edges = index, 0
            edges += size
        yield start, len(sizes)

    def predict(self, features, training):
        slices = self.intervals([example.num_edges() for example in features])
        return torch.cat([self.raw(features[a:b]) for a, b in slices])

    def loss(self, positive, negative):
        pos, neg = self.raw(positive), self.raw(negative)
        values = torch.cat((pos, neg)).sigmoid()
        labels = torch.cat((torch.ones_like(pos), torch.zeros_like(neg)))
        return self.loss_function(values, labels)

    def microbatch_backward(self, positive, negative):
        sizes = [a.num_edges() + b.num_edges() for a, b in zip(positive, negative)]
        total = 0.
        for start, stop in self.intervals(sizes):
            loss = self.loss(positive[start:stop], negative[start:stop])
            contribution = loss * ((stop - start) / len(positive))
            if not torch.isfinite(contribution):
                raise RuntimeError('REST loss became nonfinite')
            contribution.backward()
            total += float(contribution.detach())
        return total

    @torch.no_grad()
    def check_equivalence(self, features):
        self.model.eval()
        scores = self.predict(features, False)
        separate = torch.cat([self.predict([example], False) for example in features])
        torch.testing.assert_close(scores, separate, atol=2e-6, rtol=1e-5)
