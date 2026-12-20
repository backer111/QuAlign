"""Eight query-conditioned support statistics, shared across all datasets.

Inputs are the existing query-edge-removed TRAIN support log-counts. No
entity lookup, target label, split indicator, or validation/test fact enters.
"""
import torch
from torch import nn
from model.dgl.graph_classifier import GraphClassifier
from controlled.native_bounded_node_context import NativeBoundedNodeClassifier


def query_context_features(context, relations, lengths, ids):
    if context.ndim not in (2, 3) or context.shape[-1] % 2:
        raise ValueError('Expected node-wise outgoing/incoming log-counts')
    device = context.device
    lengths = torch.as_tensor(lengths, device=device, dtype=torch.long)
    relations = torch.as_tensor(relations, device=device, dtype=torch.long)
    ids = ids.to(device).reshape(-1)
    batch_ids = torch.repeat_interleave(torch.arange(len(lengths), device=device), lengths)
    heads = (ids == 1).nonzero().reshape(-1)
    tails = (ids == 2).nonzero().reshape(-1)
    expected = torch.arange(len(lengths), device=device)
    if not torch.equal(batch_ids[heads], expected) or not torch.equal(batch_ids[tails], expected):
        raise ValueError('Expected exactly one query head/tail in each graph')
    if len(batch_ids) != context.shape[-2] or len(relations) != len(lengths):
        raise ValueError('Graph/query alignment changed')
    half = context.shape[-1] // 2
    if bool(torch.any(relations < 0)) or bool(torch.any(relations >= half)):
        raise ValueError('Relation not in the TRAIN relation vocabulary')
    outgoing, incoming = context[..., :half], context[..., half:]
    out_sum, in_sum = outgoing.sum(-1, keepdim=True), incoming.sum(-1, keepdim=True)
    query = relations[batch_ids].reshape(-1, 1)
    if context.ndim == 3:
        query = query.unsqueeze(0).expand(context.shape[0], -1, -1)
    features = [outgoing.gather(-1, query) / (1 + out_sum),
                incoming.gather(-1, query) / (1 + in_sum),
                out_sum / (1 + out_sum), in_sum / (1 + in_sum)]
    # Bounded profile agreement with the two native query endpoints. Profiles
    # derive from support counts, never global entity identities or labels.
    for profile in (outgoing, incoming):
        normalized = profile / profile.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
        for roots in (heads, tails):
            root_profiles = normalized.index_select(-2, roots).index_select(-2, batch_ids)
            features.append((normalized * root_profiles).sum(-1, keepdim=True))
    return torch.cat(features, dim=-1)


class NativeQueryContextClassifier(NativeBoundedNodeClassifier):
    variant = 'query8'

    def __init__(self, params, relation2id):
        super().__init__(params, relation2id)
        # Preserve the native model's subsequent RNG stream and all shared
        # GraIL weights. Both full/zero arms have exactly the same capacity.
        with torch.random.fork_rng(devices=[]):
            self.node_context_projection = nn.Sequential(
                nn.Linear(8, self.node_context_dim, bias=False),
                nn.LayerNorm(self.node_context_dim, elementwise_affine=False), nn.GELU())
        self.architecture_version = 'native_preserved_query8_support_context_v1'
        self.context_normalization = 'eight_query_conditioned_bounded_support_statistics_v1'
        self.projected_context_input_dim = 8

    def forward(self, data):
        graph, relations = data
        feat = graph.ndata['feat']
        if feat.shape[1] != self.raw_input_dim:
            raise ValueError('Incomplete support-count inputs')
        context = feat[:, self.original_drnl_dim:]
        if bool(torch.any(context < 0)) or not bool(torch.isfinite(context).all()):
            raise ValueError('Invalid support counts')
        if self.node_context_mode == 'zero' and bool(torch.any(context != 0)):
            raise ValueError('Nonzero input in matched zero control')
        features = query_context_features(context, relations, graph.batch_num_nodes, graph.ndata['id'])
        local = graph.local_var()
        local.ndata['feat'] = torch.cat([feat[:, :self.original_drnl_dim],
                                       self.node_context_projection(features)], dim=1)
        return GraphClassifier.forward(self, (local, relations))
