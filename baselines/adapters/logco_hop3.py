"""Evaluate LogCo Lmax=2 with released three-hop GNN options and paper-aligned loss."""

from collections import OrderedDict
import importlib
from pathlib import Path
import sys
import types

import dgl
import torch
from torch import nn

from common_protocol import sha
from logco_adapter import LogCoContext, LogCoModel, LogCoRecipe, REPO
from portable_context_hop3 import PortableHop3


class LogCoUpratedContext(LogCoContext):
    def __init__(self, dataset, entities, relations, purpose, max_length):
        self.max_length = max_length
        self.graph_context = PortableHop3(dataset, entities, relations, purpose)
        self.paths = OrderedDict()


class LogCoHop3Model(LogCoModel):
    def __init__(self, relations):
        nn.Module.__init__(self)
        package = types.ModuleType('official_logco')
        package.__path__ = [str(REPO / 'model')]
        sys.modules[package.__name__] = package
        module = importlib.import_module('official_logco.dgl.graph_classifier')
        self.device = torch.device('cuda')
        options = types.SimpleNamespace(
            max_label_value=[3, 3], num_rels=len(relations), aug_num_rels=len(relations),
            inp_dim=8, emb_dim=32, rel_emb_dim=32, attn_rel_emb_dim=32, num_bases=4, num_gcn_layers=3,
            dropout=0., edge_dropout=.5, gnn_agg_type='sum', has_attn=True, self_attn=True,
            add_ht_emb=True, add_pt_emb=True, device=self.device,
        )
        self.classifier = module.GraphClassifier(options, {r: i for i, r in enumerate(relations)})
        self.path_conv = nn.Conv1d(32, 32, kernel_size=2)


class LogCoHop3(LogCoRecipe):
    method = 'LogCo-Lmax2-hop3'
    hop = 3
    validation_every = 3

    def __init__(self, relations):
        self.max_path_length = 2
        self.relations = relations
        self.model = LogCoHop3Model(relations).cuda()
        self.config = dict(
            source='https://github.com/pyd418/LogCo', source_commit='7b6b5795cac46a5ff7c781f93d03c741f48ced71',
            paper='https://aclanthology.org/2022.emnlp-main.286/',
            source_hashes={p.relative_to(REPO).as_posix(): sha(p) for p in (
                REPO / 'train.py', REPO / 'model/dgl/graph_classifier.py', REPO / 'model/dgl/layers_new.py',
                REPO / 'model/dgl/rgcn_model.py', REPO / 'relational_path/path_process.py', REPO / 'managers/trainer.py',
            )},
            graph_context_sha256=sha(Path(__file__).with_name('portable_context_hop3.py')),
            reused_adapter_sha256=sha(Path(__file__).with_name('logco_adapter.py')),
            epochs=self.epochs, batch_size=self.batch_size, eval_batch_size=self.eval_batch_size,
            margin=10., lr=.001, weight_decay=.0005, optimizer='Adam', lambda_path_contrast=1.,
            lambda_relation_classification=1., max_path_length=2, hidden_dim=32, num_gcn_layers=3,
            trainable_path_encoder='Shared registered width-two Conv1d',
            adaptation=[
                'Original three-hop GNN; use only directed factual paths of length at most two.',
                'Replace detached demo loss and random per-forward CNN with differentiable paper objective.',
                'Remove the query edge from factual paths. Empty paths have zero aggregate and no auxiliary loss.',
                'Use full QRT VALID candidates at declared three-epoch intervals and at the final epoch.',
            ],
            reporting_label='LogCo Lmax=2 (release fixes, matched protocol)',
            runtime=dict(torch=torch.__version__, dgl=dgl.__version__),
        )

    def context(self, dataset, entities, purpose):
        return LogCoUpratedContext(dataset, entities, self.relations, purpose, self.max_path_length)
