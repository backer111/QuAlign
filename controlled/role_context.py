"""Required runtime helpers extracted verbatim from the frozen source; see evidence manifest."""
import numpy as np
import torch

class RelationProfiles:
    def __init__(self, adjacency):
        self.adjacency = adjacency
        self.num_relations = len(adjacency)
        self.counts = np.stack([np.asarray(a.sum(axis=1)).reshape(-1)
                                for a in adjacency] +
                               [np.asarray(a.sum(axis=0)).reshape(-1)
                                for a in adjacency], axis=1).astype(np.float32)

    def pair(self, head, tail, relation):
        features = self.counts[[head, tail]].copy()
        # Remove ALL copies of the queried fact, without exposing this branch.
        multiplicity = float(self.adjacency[relation][head, tail])
        if multiplicity:
            features[0, relation] -= multiplicity
            features[1, self.num_relations + relation] -= multiplicity
            if head == tail:
                features[0, self.num_relations + relation] -= multiplicity
                features[1, relation] -= multiplicity
        if (features < -1e-5).any():
            raise ValueError('Support-degree subtraction produced a negative count')
        return np.log1p(np.maximum(features, 0.))

    def attach(self, graph, head, tail, relation):
        features = torch.zeros((graph.number_of_nodes(), 2 * self.num_relations))
        features[0:2] = torch.from_numpy(self.pair(head, tail, relation))
        graph.ndata['role_context'] = features
        return graph
