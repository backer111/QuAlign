"""Use ConGLR's official coupled graph model with the current DGL tensor API."""

from collections import OrderedDict
import ast
import importlib
from pathlib import Path
import re
import sys
import types

import dgl
import networkx as nx
import numpy as np
import torch

from common_protocol import ROOT, sha
from portable_graph_context import PortableContext

REPO = ROOT / 'baselines/upstream/ConGLR/ConGLR/src'
MODEL_ROOT = REPO / 'model/cg_gcn2'


def default_options(path):
    options = {}
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != 'add_argument' or not node.args:
            continue
        keywords = {item.arg: item.value for item in node.keywords}
        if 'default' in keywords:
            name = ast.literal_eval(node.args[0]).lstrip('-').replace('-', '_')
            options[name] = ast.literal_eval(keywords['default'])
    return options


def patched_classifier_class():
    package = types.ModuleType('official_conglr')
    package.__path__ = [str(MODEL_ROOT)]
    sys.modules[package.__name__] = package
    for name in ('layers', 'gcn_model', 'graph_classifier'):
        source = MODEL_ROOT / f'{name}.py'
        module = types.ModuleType(f'official_conglr.{name}')
        module.__package__ = 'official_conglr'
        module.__file__ = str(source)
        sys.modules[module.__name__] = module
        code = re.sub(r'\.batch_num_(nodes|edges)\b(?!\()', r'.batch_num_\1().tolist()', source.read_text())
        if name == 'graph_classifier':
            assert code.count('.float().numpy()') == 2
            code = code.replace('.float().numpy()', '.float()')
        if name == 'gcn_model':
            old = "cg.ndata['feat'][index3==1] = cg.ndata['feat'][index3==1] * 0.5 + cg_feat[index3==1] * 0.5"
            replacement = ("cg.ndata['feat'] = torch.where((index3 == 1).unsqueeze(-1), "
                           "cg.ndata['feat'] * 0.5 + cg_feat * 0.5, cg.ndata['feat'])")
            assert code.count(old) == 1
            code = code.replace(old, replacement)
        exec(compile(code, str(source), 'exec'), module.__dict__)
    return importlib.import_module('official_conglr.graph_classifier').GraphClassifier


def simple_edge_paths(graph, source, target, cutoff):
    # NetworkX 2.4 predates all_simple_edge_paths. Match adjacency and multiedge order.
    def visit(node, visited, path):
        if len(path) >= cutoff:
            return
        for neighbor, edges in graph[node].items():
            if neighbor in visited:
                continue
            for rel in edges:
                updated = path + [(node, neighbor, rel)]
                if neighbor == target:
                    yield updated
                else:
                    yield from visit(neighbor, visited | {neighbor}, updated)
    return visit(source, {source}, [])


def context_builder():
    source = REPO / 'utils/context_graph.py'
    text = source.read_text().split('\ndef get_context_graph(', 1)[1]
    text = 'def get_context_graph(' + text.split('\ndef get_context_graph2(', 1)[0]
    text = text.replace("cg_dgl = dgl.DGLGraph(multigraph=True)\n    cg_dgl.from_networkx(cg_nx, edge_attrs=['type'])",
                        "cg_dgl = dgl.from_networkx(cg_nx, edge_attrs=['type'])")
    text = text.replace('dtype=np.int)', 'dtype=np.int64)')
    text = text.replace("target_label = subgraph.edata['label'][0]", "target_label = int(subgraph.edata['label'][0])")
    text = re.sub(r"(    cg_dgl\.ndata\['[^']+'\] = )([^\n#]+?)(\s*(?:#.*)?\n)", r'\1torch.as_tensor(\2)\3', text)
    text = text.replace('nx.all_simple_edge_paths', 'simple_edge_paths')
    namespace = dict(dgl=dgl, np=np, nx=nx, torch=torch, simple_edge_paths=simple_edge_paths)
    exec(compile(text, str(source), 'exec'), namespace)
    return namespace['get_context_graph']


class CoupledContext:
    def __init__(self, dataset, entities, relations, purpose, builder):
        self.graph_context = PortableContext(dataset, entities, relations, cache_name='conglr-' + purpose)
        self.builder = builder
        self.context_cache = OrderedDict()

    def get(self, row):
        graph, signature = self.graph_context.graph(row, need_identity=True)
        contextual = self.context_cache.get(signature)
        if contextual is None:
            contextual = self.builder(graph)
            self.context_cache[signature] = contextual
            if len(self.context_cache) > 2048:
                self.context_cache.popitem(last=False)
        else:
            self.context_cache.move_to_end(signature)
        return (graph, contextual, int(row[2])), signature

    def close(self):
        self.context_cache.clear()
        self.graph_context.close()


class ConGLRRecipe:
    method = 'ConGLR'
    epochs = 10
    batch_size = 16
    eval_batch_size = 32

    def __init__(self, relations):
        self.relations = relations
        self.device = torch.device('cuda')
        options = default_options(REPO / 'train.py')
        options.update(gpu=0, device=self.device, max_label_value=[2, 2], num_rels=len(relations),
                       aug_num_rels=len(relations), inp_dim=6, lr=.001, l2=.0005)
        self.params = types.SimpleNamespace(**options)
        self.model = patched_classifier_class()(self.params, {r: i for i, r in enumerate(relations)}).cuda()
        self.builder = context_builder()
        self.config = dict(source='https://github.com/qikalin/ConGLR',
                           source_commit='681339f61ef2ed3def6fee2ea4bf80ed011ce0d3',
                           source_hashes={str(path.relative_to(REPO)): sha(path) for path in (
                               MODEL_ROOT / 'graph_classifier.py', MODEL_ROOT / 'gcn_model.py', MODEL_ROOT / 'layers.py',
                               MODEL_ROOT / 'aggregators.py', REPO / 'utils/context_graph.py', REPO / 'train.py')},
                           graph_context_sha256=sha(Path(__file__).with_name('portable_graph_context.py')),
                           epochs=self.epochs, batch_size=self.batch_size, eval_batch_size=self.eval_batch_size,
                           lr=.001, weight_decay=.0005, optimizer='Adam', margin=self.params.margin,
                           context_paths_max_length=3, context_paths_cutoff=200,
                           runtime=dict(dgl=dgl.__version__, torch=torch.__version__),
                           architecture={key: options[key] for key in (
                               'emb_dim', 'rel_emb_dim', 'num_gcn_layers', 'num_bases', 'dropout',
                               'edge_dropout', 'cg_agg_type', 'gnn_agg_type', 'has_attn', 'no_jk')},
                           adapter_changes=[
                               'Official cg_gcn2 coupled relation-path-entity context model',
                               'Recommended run_bash.py training hyperparameters and original all-pairs margin loss',
                               'DGL CUDA compatibility for batch count APIs and tensor feature assignments',
                               'Context feature update uses out-of-place torch.where to keep autograd inputs intact',
                               'Original context edge-path enumeration order on NetworkX 2.4',
                               'Same QRT TRAIN-only enclosing graphs and held-out candidate inputs',
                           ])

    def context(self, dataset, entities, purpose):
        return CoupledContext(dataset, entities, self.relations, purpose, self.builder)

    def optimizer(self):
        return torch.optim.Adam(self.model.parameters(), lr=.001, weight_decay=.0005)

    def predict(self, features, training):
        graphs, contexts, relation_labels = zip(*features)
        graph = dgl.batch(graphs)
        context = dgl.batch(contexts)
        # Preserve the official index offsets from batch_utils.collate_dgl.
        indexes = context.ndata['f3'].clone()
        graph_offset = context_offset = 0
        for nodes, counts in zip(graph.batch_num_nodes().tolist(), context.batch_num_nodes().tolist()):
            section = indexes[context_offset:context_offset + counts]
            section[section >= 0] += graph_offset
            graph_offset += nodes
            context_offset += counts
        context.ndata['f3'] = indexes
        labels = torch.tensor(relation_labels, device=self.device)
        return self.model((graph.to(self.device), context.to(self.device), labels))

    def loss(self, positive, negative):
        pos = self.predict(positive, training=True).reshape(-1, 1)
        neg = self.predict(negative, training=True).reshape(1, -1)
        return (self.params.margin + neg - pos).clamp_min(0).sum()
