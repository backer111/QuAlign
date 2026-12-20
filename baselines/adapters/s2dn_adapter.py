"""AAAI S2DN on the fixed QRT candidate corpus, using its released model."""

import importlib
from pathlib import Path
import sys
import types

import dgl
import torch
from torch import nn

from common_protocol import ROOT, sha
from portable_context_hop3 import PortableHop3
from snri_hop3 import upstream_defaults

REPO = ROOT / 'baselines/upstream/S2DN'
MODEL_ROOT = REPO / 'model/dgl'
DEVICE = torch.device('cuda:0')


def released_modules():
    # Use private namespaces so the QRT and baseline packages named "model" and "utils" cannot collide.
    utils = types.ModuleType('s2dn_utils')
    utils.__path__ = [str(REPO / 'utils')]
    sys.modules[utils.__name__] = utils
    package = types.ModuleType('s2dn_model')
    package.__path__ = [str(MODEL_ROOT)]
    sys.modules[package.__name__] = package
    source = MODEL_ROOT / 'layers.py'
    layers = types.ModuleType('s2dn_model.layers')
    layers.__package__ = package.__name__
    layers.__file__ = str(source)
    sys.modules[layers.__name__] = layers
    code = source.read_text().replace('from utils.graph_utils import', 'from s2dn_utils.graph_utils import')
    exec(compile(code, str(source), 'exec'), layers.__dict__)
    return importlib.import_module('s2dn_model.graph_classifier').GraphClassifier


def gpu_learned_graph(self, batch_graph):
    graphs = []
    counts = batch_graph.batch_num_nodes().tolist()
    for nodes in batch_graph.ndata['h'].split(counts):
        features, adjacency = self.gsl(nodes)
        source, target = adjacency.detach().nonzero(as_tuple=True)
        graph = dgl.graph((source, target), num_nodes=len(nodes), device=nodes.device)
        graph = dgl.add_self_loop(graph)
        # The published repository detaches this branch here and uses unweighted GraphConv.
        graph.ndata['h'] = features.detach()
        graphs.append(graph)
    return dgl.batch(graphs)


class Context:
    def __init__(self, dataset, entities, relations, purpose):
        self.data = PortableHop3(dataset, entities, relations, purpose)

    def get(self, row):
        return self.data.graph(row, need_identity=True)

    def close(self):
        self.data.close()


class S2DN:
    method = 'S2DN'
    hop = 3
    shuffle_training = False
    eval_seed = 2026

    def __init__(self, relations, dataset):
        self.options = upstream_defaults(REPO / 'train.py')
        self.epochs = self.options['num_epochs']
        self.batch_size = self.options['batch_size']
        self.eval_batch_size = 32
        self.validation_every = self.options['eval_every']
        self.relations = relations
        source = released_modules()
        self.reference_graph_learner = source.batch_graph_learner
        options = types.SimpleNamespace(**dict(self.options, dataset=dataset, max_label_value=[3, 3],
                                                num_rels=len(relations), aug_num_rels=len(relations),
                                                inp_dim=8, device=DEVICE))
        self.model = source(options, {r: i for i, r in enumerate(relations)}).to(DEVICE)
        self.model.batch_graph_learner = types.MethodType(gpu_learned_graph, self.model)
        self.margin = nn.MarginRankingLoss(self.options['margin'], reduction='sum')
        self.config = dict(
            source='https://github.com/xiaomingaaa/SDN', source_commit='605809ae8fc6bba8d99f3ebc1346a7f41ab4c77f',
            paper='https://ojs.aaai.org/index.php/AAAI/article/view/33346',
            source_hashes={str(path.relative_to(REPO)): sha(path) for path in (
                REPO / 'train.py', REPO / 'managers/trainer.py', REPO / 'utils/graph_utils.py',
                *sorted(MODEL_ROOT.glob('*.py')),
            )},
            context_sha256=sha(Path(__file__).with_name('portable_context_hop3.py')),
            source_training_defaults=self.options, epochs=self.epochs, batch_size=self.batch_size,
            eval_batch_size=self.eval_batch_size, evaluation_rng_seed=self.eval_seed,
            release_details=[
                'Use the released structural branch, including detachment and its unweighted GraphConv.',
                'Keep released train-time Gumbel, feature noise and relaxed Bernoulli draws.',
                'Freeze one evaluation RNG seed before all scoring; reseed each deterministic batch and restore RNG.',
                'Build learned graph on-device and require forward parity against the official SciPy conversion.',
            ],
            runtime=dict(torch=torch.__version__, dgl=dgl.__version__),
        )

    def context(self, dataset, entities, purpose):
        return Context(dataset, entities, self.relations, purpose)

    def optimizer(self):
        return torch.optim.Adam(self.model.parameters(), self.options['lr'], weight_decay=self.options['l2'])

    def raw(self, features):
        graph = dgl.batch(features).to(DEVICE)
        relations = torch.stack([example.edata['label'][0] for example in features]).to(DEVICE)
        return self.model((graph, relations))[0].reshape(-1)

    def predict(self, features, training):
        if training:
            return self.raw(features)
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(self.eval_seed)
            return self.raw(features)

    def loss(self, positive, negative):
        pos, neg = self.raw(positive), self.raw(negative)
        return self.margin(pos, neg, torch.ones_like(pos))

    @torch.no_grad()
    def check_equivalence(self, features):
        self.model.eval()
        measured = self.predict(features, training=False)
        optimized = self.model.batch_graph_learner
        self.model.batch_graph_learner = types.MethodType(self.reference_graph_learner, self.model)
        try:
            reference = self.predict(features, training=False)
            torch.testing.assert_close(measured, reference, rtol=1e-5, atol=1e-6)
        finally:
            self.model.batch_graph_learner = optimized
