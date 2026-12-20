"""Official three-hop SNRI with its relation bags, neighboring paths and MI loss."""

import ast
import importlib
from pathlib import Path
import sys
import types

import dgl
import torch

from common_protocol import ROOT, sha
from faster_graph_execution import snri_paths
from portable_context_hop3 import PortableHop3
from snri_adapter import OfficialSNRI

REPO = ROOT / 'baselines/upstream/SNRI'


def upstream_defaults(path):
    values = {}
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != 'add_argument' or not node.args:
            continue
        keyword = {item.arg: item.value for item in node.keywords}
        name = ast.literal_eval(node.args[0]).lstrip('-').replace('-', '_')
        if 'default' in keyword:
            values[name] = ast.literal_eval(keyword['default'])
        elif 'action' in keyword:
            values[name] = ast.literal_eval(keyword['action']) == 'store_false'
    return values


class SNRIModel(OfficialSNRI):
    def __init__(self, relations, defaults):
        torch.nn.Module.__init__(self)
        package = types.ModuleType('official_snri')
        package.__path__ = [str(REPO / 'model')]
        sys.modules[package.__name__] = package
        module = importlib.import_module('official_snri.dgl.graph_classifier')
        self.params = types.SimpleNamespace(**dict(
            defaults, max_label_value=[3, 3], num_rels=len(relations), aug_num_rels=len(relations),
            inp_dim=8 + defaults['sem_dim'], device=torch.device('cuda'),
        ))
        self.core = module.GraphClassifier(self.params, {r: i for i, r in enumerate(relations)}, None).cuda()
        self.core.nei_rel_path = types.MethodType(snri_paths, self.core)
        self.margin = torch.nn.MarginRankingLoss(self.params.margin, reduction='sum')
        self.bce = torch.nn.BCEWithLogitsLoss()


class Context:
    def __init__(self, dataset, entities, relations, purpose):
        self.data = PortableHop3(dataset, entities, relations, purpose, use_neighbor_relations=True)

    def get(self, row):
        return self.data.graph(row, need_identity=True)

    def close(self):
        self.data.close()


class SNRIRecipe:
    method = 'SNRI-hop3'
    hop = 3
    sort_training = True

    def __init__(self, relations):
        self.options = upstream_defaults(REPO / 'train.py')
        self.epochs = self.options['num_epochs']
        self.batch_size = self.options['batch_size']
        self.eval_batch_size = 32
        self.validation_every = self.options['eval_every']
        self.relations = relations
        self.model = SNRIModel(relations, self.options)
        if self.options['hop'] != self.hop:
            raise RuntimeError('SNRI radius differs from pinned source')
        self.config = dict(
            source='https://github.com/Tebmer/SNRI', source_commit='0ff40e2a92750d5f7d963f828055d8e4edb4b213',
            source_hashes={str(p.relative_to(REPO)): sha(p) for p in sorted((REPO / 'model/dgl').glob('*.py'))},
            source_train_sha256=sha(REPO / 'train.py'), source_training_defaults=self.options,
            vectorized_path_sha256=sha(Path(__file__).with_name('faster_graph_execution.py')),
            context_sha256=sha(Path(__file__).with_name('portable_context_hop3.py')),
            reused_adapter_sha256=sha(Path(__file__).with_name('snri_adapter.py')),
            epochs=self.epochs, batch_size=self.batch_size, eval_batch_size=self.eval_batch_size,
            validation_grid=list(range(self.validation_every, self.epochs + 1, self.validation_every)),
            adaptation='Official three-hop TRAIN-only support; fixed QRT candidates; epoch-boundary VALID grids.',
            runtime=dict(torch=torch.__version__, dgl=dgl.__version__),
        )

    def context(self, dataset, entities, purpose):
        return Context(dataset, entities, self.relations, purpose)

    def optimizer(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.options['lr'], weight_decay=self.options['l2'])

    def predict(self, features, training):
        return self.model(features)

    def loss(self, positive, negative):
        return self.model.training_loss(positive, negative)
