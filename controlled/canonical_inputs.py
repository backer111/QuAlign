"""Score each identical GNN input once, irrespective of its evaluation label.

Keys contain exactly the graph features read by GraIL plus the query relation.
Support-derived role profiles are scored separately and never conflated with a
GNN graph key. No graph-isomorphism approximation or entity-name feature is used.
"""
import hashlib
import numpy as np
import torch
import dgl
from controlled.train import FrozenGraphs
from utils.graph_utils import send_graph_to_device


def canonical_graph(graph, relation):
    source, target = [v.detach().cpu().numpy() for v in graph.edges()]
    edge_type = graph.edata['type'].detach().cpu().numpy()
    edge_label = graph.edata['label'].detach().cpu().numpy()
    edges = np.stack([source, target, edge_type, edge_label], axis=1).astype(np.int64)
    if len(edges):
        edges = edges[np.lexsort(tuple(edges[:, i] for i in range(3, -1, -1)))]
    features = graph.ndata['feat'].detach().cpu().contiguous()
    anchors = graph.ndata['id'].detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(np.array([graph.number_of_nodes(), int(relation)], dtype=np.int64).tobytes())
    for array in (features.numpy(), anchors.numpy(), edges):
        digest.update(str((array.shape, array.dtype)).encode()); digest.update(array.tobytes())
    clean = dgl.DGLGraph(); clean.add_nodes(graph.number_of_nodes())
    if len(edges):
        clean.add_edges(edges[:, 0], edges[:, 1])
    clean.ndata['feat'] = features.clone()
    clean.ndata['id'] = anchors.clone()
    clean.edata['type'] = torch.tensor(edges[:, 2], dtype=torch.long)
    clean.edata['label'] = torch.tensor(edges[:, 3], dtype=torch.long)
    return digest.hexdigest(), clean


class CanonicalGNNInputs:
    def __init__(self, graphs, relations):
        if len(graphs) != len(relations):
            raise ValueError('Graph/relation alignment failed')
        self.graphs, self.relations, self.inverse, self.keys = [], [], [], []
        lookup = {}
        for graph, relation in zip(graphs, relations):
            key, clean = canonical_graph(graph, relation)
            if key not in lookup:
                lookup[key] = len(self.graphs)
                self.graphs.append(clean); self.relations.append(int(relation)); self.keys.append(key)
            self.inverse.append(lookup[key])
        self.inverse = np.asarray(self.inverse, dtype=np.int64)

    def score(self, gnn, device='cpu', batch_size=64):
        device = torch.device(device)
        gnn.eval()
        values = []
        with torch.no_grad():
            for start in range(0, len(self.graphs), batch_size):
                graph = dgl.batch([FrozenGraphs.copy_graph(g) for g in self.graphs[start:start + batch_size]])
                graph = send_graph_to_device(graph, device)
                relation = torch.tensor(self.relations[start:start + batch_size], dtype=torch.long, device=device)
                values.append(gnn((graph, relation)).reshape(-1).detach().cpu().numpy())
        unique = np.concatenate(values)
        if not np.isfinite(unique).all():
            raise ValueError('Non-finite canonical GNN score')
        return unique[self.inverse]
