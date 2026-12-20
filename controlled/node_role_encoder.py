"""Required runtime helpers extracted verbatim from the frozen source; see evidence manifest."""
import copy
import numpy as np
import torch
from torch import nn
from model.dgl.graph_classifier import GraphClassifier

def node_context_features(profiles, nodes, head, tail, relation, mode='full'):
    if mode not in ('full', 'zero'):
        raise ValueError('Unknown node-context input mode')
    nodes = np.asarray(nodes, dtype=np.int64)
    features = profiles.counts[nodes].copy()
    multiplicity = float(profiles.adjacency[relation][head, tail])
    if multiplicity:
        features[nodes == head, relation] -= multiplicity
        features[nodes == tail, profiles.num_relations + relation] -= multiplicity
    if (features < -1e-5).any():
        raise ValueError('Query-edge removal produced negative support counts')
    features = np.log1p(np.maximum(features, 0.))
    if mode == 'zero':
        features.fill(0.)
    return features.astype(np.float32, copy=False)

def append_node_context(graph, nodes, profiles, head, tail, relation, mode='full'):
    if graph.number_of_nodes() != len(nodes):
        raise ValueError('Original node IDs do not align with the subgraph')
    features = node_context_features(profiles, nodes, head, tail, relation, mode)
    role = torch.from_numpy(features).to(graph.ndata['feat'].device)
    graph.ndata['feat'] = torch.cat([graph.ndata['feat'], role], dim=1)
    return graph

class NodeRoleGraphClassifier(GraphClassifier):
    def __init__(self, params, relation2id):
        adjusted = copy.copy(params)
        adjusted.inp_dim = params.original_drnl_dim + params.node_context_dim
        super().__init__(adjusted, relation2id)
        self.original_drnl_dim = int(params.original_drnl_dim)
        self.node_context_input_dim = 2 * len(relation2id)
        self.node_context_dim = int(params.node_context_dim)
        self.node_context_mode = params.node_context_mode
        self.raw_input_dim = self.original_drnl_dim + self.node_context_input_dim
        self.feature_schema = 'DRNL_plus_query_edge_removed_support_relation_counts_v1'
        self.node_context_projection = nn.Sequential(
            nn.Linear(self.node_context_input_dim, self.node_context_dim),
            nn.LayerNorm(self.node_context_dim), nn.GELU())

    def forward(self, data):
        graph, relations = data
        features = graph.ndata['feat']
        if features.shape[1] != self.raw_input_dim:
            raise ValueError('This model requires its complete node-context input schema')
        context = features[:, self.original_drnl_dim:]
        if self.node_context_mode == 'zero' and bool(torch.any(context != 0)):
            raise ValueError('The zero-context control received nonzero context inputs')
        local = graph.local_var()
        local.ndata['feat'] = torch.cat([features[:, :self.original_drnl_dim],
                                        self.node_context_projection(context)], dim=1)
        return super().forward((local, relations))
