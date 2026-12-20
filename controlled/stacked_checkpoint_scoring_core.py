"""Inference-only stacked checkpoint execution; requires frozen VALID equivalence proof.

No model/input/weight changes. Fixed graph batches64, edge chunks4096, float64.
Unsupported layer/architecture variants fail rather than silently approximating.
"""
import time
import numpy as np
import torch
import torch.nn.functional as F
import dgl
from controlled.train import FrozenGraphs
from model.dgl.aggregators import SumAggregator


class StackedCheckpoints:
    def __init__(self, template, checkpoints, device):
        self.device = torch.device(device)
        self.count = len(checkpoints)
        self.template = template
        if not self.count or template.params.gnn_agg_type != 'sum':
            raise ValueError('Expected at least one configured sum-GraIL checkpoint')
        for layer in template.gnn.layers:
            if type(layer.aggregator) is not SumAggregator or layer.bias is not None or layer.activation is not F.relu:
                raise ValueError('Unsupported RGCN layer')
        states = [torch.load(p, map_location='cpu') for p in checkpoints]
        expected = template.state_dict()
        if any(set(s) != set(expected) for s in states):
            raise ValueError('Checkpoint tensor names changed')
        self.weights = {}
        for key, original in expected.items():
            if any(s[key].shape != original.shape for s in states):
                raise ValueError('Checkpoint tensor dimensions changed')
            self.weights[key] = torch.stack([s[key].double() for s in states]).to(self.device)
        self.context = hasattr(template, 'node_context_projection')
        if self.context:
            p = template.node_context_projection
            if len(p) != 3 or type(p[0]) is not torch.nn.Linear or type(p[1]) is not torch.nn.LayerNorm or type(p[2]) is not torch.nn.GELU or p[2].approximate != 'none':
                raise ValueError('Unsupported context projection')

    def linear(self, x, name):
        value = torch.bmm(x, self.weights[name + '.weight'].transpose(1, 2))
        if name + '.bias' in self.weights:
            value = value + self.weights[name + '.bias'][:, None, :]
        return value

    def __call__(self, graph, relations):
        k = self.count
        feat = graph.ndata['feat'].double().to(self.device)
        features = feat[None].expand(k, -1, -1)
        if self.context:
            model = self.template
            if feat.shape[1] != model.raw_input_dim:
                raise ValueError('Incomplete context input')
            ctx = features[:, :, model.original_drnl_dim:]
            if model.node_context_mode == 'zero' and bool(torch.any(ctx != 0)):
                raise ValueError('Nonzero input in matched zero control')
            ctx = self.linear(ctx, 'node_context_projection.0')
            layer = model.node_context_projection[1]
            ctx = F.layer_norm(ctx, layer.normalized_shape, None, None, layer.eps)
            ctx = ctx * self.weights['node_context_projection.1.weight'][:, None] + self.weights['node_context_projection.1.bias'][:, None]
            ctx = F.gelu(ctx, approximate='none')
            features = torch.cat([features[:, :, :model.original_drnl_dim], ctx], dim=-1)
        source, target = graph.all_edges(order='eid')
        source, target = source.to(self.device), target.to(self.device)
        types = graph.edata['type'].to(self.device)
        labels = graph.edata['label'].to(self.device)
        active = (graph.in_degrees().to(self.device) > 0)[None, :, None]
        representations = []
        for i, layer in enumerate(self.template.gnn.layers):
            prefix = 'gnn.layers.%d.' % i
            basis = self.weights[prefix + 'weight'].reshape(k, layer.num_bases, -1)
            weights = torch.bmm(self.weights[prefix + 'w_comp'], basis).reshape(k, layer.num_rels, layer.inp_dim, layer.out_dim)
            summed = torch.zeros((k, graph.number_of_nodes(), layer.out_dim), dtype=torch.float64, device=self.device)
            for start in range(0, graph.number_of_edges(), 4096):
                sl = slice(start, start + 4096)
                src, dst, ty, lab = source[sl], target[sl], types[sl], labels[sl]
                a, b = features[:, src], features[:, dst]
                expanded = weights[:, ty]
                transformed = torch.bmm(a.reshape(-1, 1, layer.inp_dim), expanded.reshape(-1, layer.inp_dim, layer.out_dim)).reshape(k, -1, layer.out_dim)
                if layer.has_attn:
                    embedding = self.weights['gnn.attn_rel_emb.weight']
                    joined = torch.cat([a, b, embedding[:, ty], embedding[:, lab]], dim=-1)
                    alpha = torch.sigmoid(self.linear(F.relu(self.linear(joined, prefix + 'A')), prefix + 'B'))
                    transformed = alpha * transformed
                summed.index_add_(1, dst, transformed)
            current = torch.bmm(features, self.weights[prefix + 'self_loop_weight'])
            features = F.relu(torch.where(active, summed + current, torch.zeros_like(current)))
            representations.append(features)
        representation = torch.stack(representations, dim=2)
        lengths = torch.as_tensor(graph.batch_num_nodes, device=self.device, dtype=torch.long)
        if int(lengths.sum()) != graph.number_of_nodes() or len(lengths) != len(relations):
            raise ValueError('Batched graph node order changed')
        batch_ids = torch.repeat_interleave(torch.arange(len(lengths), device=self.device), lengths)
        means = torch.zeros((k, len(lengths), representation.shape[2], representation.shape[3]), dtype=torch.float64, device=self.device)
        means.index_add_(1, batch_ids, representation)
        means = means / lengths[None, :, None, None]
        anchor = graph.ndata['id'].to(self.device)
        heads = (anchor == 1).nonzero().reshape(-1)
        tails = (anchor == 2).nonzero().reshape(-1)
        expected_ids = torch.arange(len(lengths), device=self.device)
        if not torch.equal(batch_ids[heads], expected_ids) or not torch.equal(batch_ids[tails], expected_ids):
            raise ValueError('Expected exactly one head/tail in every candidate graph')
        parts = [means.reshape(k, len(lengths), -1)]
        if self.template.params.add_ht_emb:
            parts += [representation[:, heads].reshape(k, len(lengths), -1), representation[:, tails].reshape(k, len(lengths), -1)]
        parts.append(self.weights['rel_emb.weight'][:, relations])
        return self.linear(torch.cat(parts, dim=-1), 'fc_layer').squeeze(-1)


def score_checkpoints(inputs, template, checkpoints, device='cuda:0', unique=None, start_index=0, on_batch=None):
    started = time.time()
    scorer = StackedCheckpoints(template, checkpoints, device)
    if unique is None:
        unique = np.empty((len(checkpoints), len(inputs.graphs)), dtype=np.float64)
    if unique.shape != (len(checkpoints), len(inputs.graphs)) or (start_index % 64 and start_index != len(inputs.graphs)):
        raise ValueError('Wrong fixed64 scoring layout')
    prepare_seconds = forward_seconds = 0.
    with torch.no_grad():
        for start in range(start_index, len(inputs.graphs), 64):
            stop = min(start + 64, len(inputs.graphs))
            tic = time.time()
            graph = dgl.batch([FrozenGraphs.copy_graph(g) for g in inputs.graphs[start:stop]])
            relations = torch.as_tensor(np.asarray(inputs.relations[start:stop]), device=scorer.device, dtype=torch.long)
            prepare_seconds += time.time() - tic
            tic = time.time()
            values = scorer(graph, relations).cpu().numpy()
            if values.shape != (len(checkpoints), stop - start) or not np.isfinite(values).all():
                raise ValueError('Malformed stacked checkpoint outputs')
            unique[:, start:stop] = values
            forward_seconds += time.time() - tic
            if on_batch is not None:
                on_batch(stop, unique)
    return unique[:, inputs.inverse], {'device': str(scorer.device), 'checkpoints': len(checkpoints), 'candidate_rows': len(inputs.inverse), 'unique_inputs': len(inputs.graphs), 'batch_size': 64, 'edge_chunk_size': 4096, 'seconds': time.time() - started, 'resumed_at_unique_input': start_index, 'prepare_seconds': prepare_seconds, 'forward_seconds': forward_seconds, 'execution': 'stacked_checkpoints_float64_v1', 'original_layers_used': False}
