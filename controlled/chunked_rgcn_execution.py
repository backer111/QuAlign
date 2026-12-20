"""Same GraIL messages, with checkpointed edge-weight expansion in training.

No relation/node inputs or trainable parameters are added. Edge dropout stays
outside recomputation, so the checkpointed function does not draw randomness.
The historical layer source and all existing experiment artifacts stay intact.
"""
import copy
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from model.dgl.layers import RGCNBasisLayer
from model.dgl.aggregators import SumAggregator


def transform_edges(features, types, weight):
    expanded = weight.index_select(0, types)
    return torch.bmm(features.unsqueeze(1), expanded).squeeze(1)


class ChunkedRGCNBasisLayer(RGCNBasisLayer):
    def propagate(self, graph, attn_rel_emb=None):
        weight = self.weight.view(self.num_bases, self.inp_dim * self.out_dim)
        weight = torch.matmul(self.w_comp, weight).view(self.num_rels, self.inp_dim, self.out_dim)
        graph.edata['w'] = self.edge_dropout(torch.ones(graph.number_of_edges(), 1).to(weight.device))
        input_key = 'feat' if self.is_input_layer else 'h'

        def messages(edges):
            features, types = edges.src[input_key], edges.data['type']
            chunks = []
            for start in range(0, len(types), self.edge_chunk_size):
                x = features[start:start + self.edge_chunk_size]
                t = types[start:start + self.edge_chunk_size]
                if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
                    value = checkpoint(transform_edges, x, t, weight, use_reentrant=False,
                                       preserve_rng_state=False)
                else:
                    value = transform_edges(x, t, weight)
                chunks.append(value)
            transformed = torch.cat(chunks, dim=0)
            message = edges.data['w'] * transformed
            current = torch.mm(edges.dst[input_key], self.self_loop_weight)
            if self.has_attn:
                attention_input = torch.cat([features, edges.dst[input_key],
                    attn_rel_emb(types), attn_rel_emb(edges.data['label'])], dim=1)
                alpha = torch.sigmoid(self.B(F.relu(self.A(attention_input))))
            else:
                alpha = torch.ones((len(types), 1)).to(device=weight.device)
            return {'curr_emb': current, 'msg': message, 'alpha': alpha}

        graph.update_all(messages, self.aggregator, None)


class SparseSumRGCNBasisLayer(RGCNBasisLayer):
    def propagate(self, graph, attn_rel_emb=None):
        if type(self.aggregator) is not SumAggregator:
            raise ValueError('The sparse execution adapter only supports the configured sum aggregator')
        features = graph.ndata['feat' if self.is_input_layer else 'h']
        weight = torch.matmul(self.w_comp, self.weight.view(self.num_bases, -1)).view(
            self.num_rels, self.inp_dim, self.out_dim)
        graph.edata['w'] = self.edge_dropout(torch.ones(graph.number_of_edges(), 1).to(weight.device))
        source, target = graph.all_edges(order='eid')
        source, target = source.to(features.device), target.to(features.device)

        def edge_messages(nodes, src, dst, types, labels, mask, weights):
            a, b = nodes[src], nodes[dst]
            transformed = transform_edges(a, types, weights)
            if self.has_attn:
                joined = torch.cat([a, b, attn_rel_emb(types), attn_rel_emb(labels)], dim=1)
                alpha = torch.sigmoid(self.B(F.relu(self.A(joined))))
            else:
                alpha = torch.ones((len(types), 1)).to(weight.device)
            return alpha * (mask * transformed)

        summed = torch.zeros((graph.number_of_nodes(), self.out_dim),
                             dtype=features.dtype, device=features.device)
        for start in range(0, graph.number_of_edges(), self.edge_chunk_size):
            sl = slice(start, start + self.edge_chunk_size)
            args = (features, source[sl], target[sl], graph.edata['type'][sl],
                    graph.edata['label'][sl], graph.edata['w'][sl], weight)
            if torch.is_grad_enabled() and (features.requires_grad or weight.requires_grad):
                messages = checkpoint(edge_messages, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                messages = edge_messages(*args)
            summed.index_add_(0, target[sl], messages)
        current = torch.mm(features, self.self_loop_weight)
        active = graph.in_degrees().to(features.device) > 0
        # Preserve the legacy zero-in-degree behavior without a float32-only DGL kernel.
        graph.ndata['h'] = torch.where(active[:, None], summed + current, torch.zeros_like(current))


def enable_chunked_execution(model, chunk_size=4096, execution='checkpoint'):
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError('A positive integer edge chunk size is required')
    if execution not in ('checkpoint', 'sparse_sum'):
        raise ValueError('Unknown execution adapter')
    for layer in model.gnn.layers:
        if type(layer) is not RGCNBasisLayer:
            raise ValueError('Only the unchanged legacy basis layer is supported')
        layer.__class__ = ChunkedRGCNBasisLayer if execution == 'checkpoint' else SparseSumRGCNBasisLayer
        layer.edge_chunk_size = chunk_size
    return model


def legacy_inference_copy(model):
    """Export exact trained tensors using the original inference layer class."""
    result = copy.deepcopy(model)
    for layer in result.gnn.layers:
        if type(layer) not in (ChunkedRGCNBasisLayer, SparseSumRGCNBasisLayer):
            raise ValueError('Expected a checkpointed training layer')
        layer.__class__ = RGCNBasisLayer
        del layer.edge_chunk_size
    if set(result.state_dict()) != set(model.state_dict()) or any(
            not torch.equal(value, model.state_dict()[key]) for key, value in result.state_dict().items()):
        raise ValueError('Legacy inference export changed trained parameters')
    return result
