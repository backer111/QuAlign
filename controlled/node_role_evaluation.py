"""Required runtime helpers extracted verbatim from the frozen source; see evidence manifest."""
import numpy as np
import torch
import dgl
from roughsets.evaluate_inductive import get_neighbor_nodes, node_label_new, prepare_features, incidence_matrix

def extract_graph_with_nodes(head, tail, relation, adjacency, support, incidence, max_labels, hop):
    """The frozen extractor's exact operation order, retaining original node IDs."""
    if head == tail:
        raise ValueError('Self-loop query requires a separate labeling protocol')
    if not hasattr(incidence, '_label_base'):
        incidence._label_base = incidence_matrix(adjacency)
        incidence._neighborhood_cache = {}
    cache = incidence._neighborhood_cache
    def neighbors(entity):
        key = (entity, hop)
        if key not in cache:
            cache[key] = frozenset(get_neighbor_nodes({entity}, incidence, hop))
        return cache[key]
    nodes = [head, tail] + sorted((neighbors(head) & neighbors(tail)) - {head, tail})
    sub = incidence._label_base[nodes, :][:, nodes]
    labels, keep = node_label_new(sub, max_distance=hop)
    nodes = np.asarray(nodes)[keep].tolist()
    labels = np.minimum(labels[keep], np.asarray(max_labels))
    original = support.subgraph(nodes)
    if original.parent_nid.tolist() != nodes:
        raise ValueError('The extracted node order changed')
    graph = dgl.DGLGraph(original)
    graph.edata['type'] = support.edata['type'][original.parent_eid]
    graph.edata['label'] = torch.full_like(graph.edata['type'], relation)
    edges = graph.edge_id(0, 1, return_array=True)
    if len(edges) == 0 or not bool((graph.edata['type'][edges] == relation).any()):
        graph.add_edge(0, 1)
        graph.edata['type'][-1] = relation
        graph.edata['label'][-1] = relation
    graph = prepare_features(graph, labels, np.asarray(max_labels, dtype=int))
    return graph, nodes
