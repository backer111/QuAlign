import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter


class GNNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, attn_dim, n_rel, rel_layer, act=lambda x: x):
        super(GNNLayer, self).__init__()
        self.n_rel = n_rel
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.attn_dim = attn_dim
        self.act = act
        self.rel_layer = rel_layer
        self.rela_embed = nn.Embedding(2 * n_rel + 1, in_dim)
        self.Ws_attn = nn.Linear(in_dim, attn_dim, bias=False)
        self.Wr_attn = nn.Linear(in_dim, attn_dim, bias=False)
        self.Wqr_attn = nn.Linear(in_dim, attn_dim)
        self.W_attn = nn.Linear(attn_dim, 1, bias=False)
        self.W_h = nn.Linear(in_dim, out_dim, bias=False)

    def combine_relations(self, rel, q_sub, q_rel, rel_layer):

        rel_embeddings = self.rela_embed(rel)
        q_rel_embeddings = self.rela_embed(q_rel)

        q_rel_embedding = q_rel_embeddings.mean(dim=0, keepdim=True)

        similarities = F.cosine_similarity(rel_embeddings, q_rel_embedding, dim=-1)

        for _ in range(rel_layer):
            attn_weights = F.softmax(similarities, dim=0)

            high_level_embedding = (rel_embeddings * attn_weights.unsqueeze(1)).sum(dim=0,
                                                                                    keepdim=True)
            high_level_embedding += q_rel_embedding
            similarities = F.cosine_similarity(rel_embeddings, high_level_embedding, dim=-1)

        high_level_options = self.get_high_level_options(rel)

        if not high_level_options:
            return rel.new_full((rel.size(0),), rel[0])

        option_embeddings = rel_embeddings[high_level_options]
        final_similarity = F.cosine_similarity(high_level_embedding, option_embeddings)
        chosen_high_rels_index = torch.argmax(final_similarity).item()
        chosen_high_rels = high_level_options[chosen_high_rels_index]

        if chosen_high_rels < 0 or chosen_high_rels >= rel.size(0):
            return rel.new_tensor(rel)

        return rel.new_tensor([chosen_high_rels] * rel.size(0))

    def get_high_level_options(self, low_rel):
        relation_embeddings = self.rela_embed.weight

        low_rel_embedding = relation_embeddings[low_rel]
        similarity = F.cosine_similarity(low_rel_embedding.unsqueeze(1), relation_embeddings.unsqueeze(0),
                                         dim=2)
        adaptive_threshold = torch.mean(similarity) - 0.12 * torch.std(similarity)
        high_level_indices = (similarity > adaptive_threshold).nonzero(as_tuple=True)[1]
        high_level_indices = high_level_indices[high_level_indices < low_rel.size(0)]

        return high_level_indices.tolist() if len(high_level_indices) > 0 else [low_rel.item()]

    def forward(self, q_sub, q_rel, hidden, edges, n_node, old_nodes_new_idx):
        sub = edges[:, 4]
        rel = edges[:, 2]
        obj = edges[:, 5]
        hs = hidden[sub]
        r_idx = edges[:, 0]
        h_qr = self.rela_embed(q_rel)[r_idx]
        hierarchical_rels = self.combine_relations(rel, q_sub, q_rel, self.rel_layer)
        hierarchical_rels = hierarchical_rels.long().to(hidden.device)

        rel_embeddings = self.rela_embed(rel)
        hr = self.rela_embed(hierarchical_rels)

        hr_weight = 0.5
        combined_hr = (1 - hr_weight) * rel_embeddings + hr_weight * hr

        mess2 = hs + combined_hr
        alpha_2 = torch.sigmoid(
            self.W_attn(nn.ReLU()(self.Ws_attn(hs) + self.Wr_attn(combined_hr) + self.Wqr_attn(h_qr)))
        )
        message = mess2 * alpha_2
        message_agg = scatter(message, index=obj, dim=0, dim_size=n_node, reduce='sum')

        hidden_new = self.W_h(message_agg)
        hidden_new = self.act(hidden_new)

        return hidden_new


class GNNModel(torch.nn.Module):
    def __init__(self, params, loader):
        super(GNNModel, self).__init__()
        self.n_layer = params.n_layer
        self.init_dim = params.init_dim
        self.hidden_dim = params.hidden_dim
        self.attn_dim = params.attn_dim
        self.n_rel = params.n_rel
        self.n_ent = params.n_ent
        self.loader = loader
        self.increase = params.increase
        self.topk = params.topk
        self.rel_layer = params.rel_layer
        acts = {'relu': nn.ReLU(), 'tanh': torch.tanh, 'idd': lambda x: x}
        act = acts[params.act]
        dropout = params.dropout

        self.layers = []
        self.Ws_layers = []
        for i in range(self.n_layer):
            self.layers.append(GNNLayer(self.hidden_dim, self.hidden_dim, self.attn_dim, self.n_rel, self.rel_layer, act=act))
            self.Ws_layers.append(nn.Linear(self.hidden_dim, 1, bias=False))
        self.layers = nn.ModuleList(self.layers)
        self.Ws_layers = nn.ModuleList(self.Ws_layers)

        self.dropout = nn.Dropout(dropout)
        self.W_final = nn.Linear(self.hidden_dim, 1, bias=False)
        self.gru = nn.GRU(self.hidden_dim, self.hidden_dim)
        self.alpha = nn.Parameter(torch.Tensor([0.7]))

    def calculate_node_chain_lengths(self, edges):
        n_node = len(set(edges[:, 0].tolist() + edges[:, 4].tolist()))
        chain_lengths = torch.zeros(n_node).cuda()
        node_chain_lengths = torch.bincount(edges[:, 4].long(), minlength=n_node).cuda()
        node_chain_lengths += torch.bincount(edges[:, 0].long(), minlength=n_node).cuda()
        chain_lengths.copy_(node_chain_lengths)
        return chain_lengths

    def soft_to_hard(self, i, hidden, nodes, n_ent, batch_size, old_nodes_new_idx, edges):
        n_node = len(nodes)
        bool_diff_node_idx = torch.ones(n_node).bool().cuda()
        bool_diff_node_idx[old_nodes_new_idx] = False
        bool_same_node_idx = ~bool_diff_node_idx
        diff_nodes = nodes[bool_diff_node_idx]
        chain_lengths = self.calculate_node_chain_lengths(edges)

        diff_node_logits = self.Ws_layers[i](hidden[bool_diff_node_idx].detach()).squeeze(-1)
        normalized_lengths = 1.0 - torch.exp(-chain_lengths[diff_nodes[:, 0]])
        combined_scores = diff_node_logits + self.alpha * normalized_lengths

        perturbation = ((torch.max(chain_lengths)+chain_lengths[diff_nodes[:, 0]]) / torch.max(chain_lengths) * 0.01)
        combined_scores += perturbation

        soft_all = torch.full((batch_size, n_ent), float('-inf')).cuda()
        soft_all[diff_nodes[:, 0], diff_nodes[:, 1]] = combined_scores
        soft_all = F.softmax(soft_all, dim=-1)

        diff_node_logits = self.topk * soft_all[diff_nodes[:, 0], diff_nodes[:, 1]]
        _, argtopk = torch.topk(soft_all, k=self.topk, dim=-1)
        r_idx = torch.arange(batch_size).unsqueeze(1).repeat(1, self.topk).cuda()
        hard_all = torch.zeros((batch_size, n_ent), dtype=torch.bool).cuda()
        hard_all[r_idx, argtopk] = True
        bool_sampled_diff_nodes = hard_all[diff_nodes[:, 0], diff_nodes[:, 1]]

        hidden[bool_diff_node_idx][bool_sampled_diff_nodes] *= (
                1 - diff_node_logits[bool_sampled_diff_nodes].detach() + diff_node_logits[
            bool_sampled_diff_nodes]).unsqueeze(1)
        bool_same_node_idx[bool_diff_node_idx] = bool_sampled_diff_nodes
        return hidden, bool_same_node_idx

    def forward(self, subs, rels, mode='transductive'):
        n = len(subs)
        n_ent = self.loader.n_ent if mode == 'transductive' else self.loader.n_ent_ind
        q_sub = torch.LongTensor(subs).cuda()
        q_rel = torch.LongTensor(rels).cuda()
        h0 = torch.zeros((1, n, self.hidden_dim)).cuda()
        nodes = torch.cat([torch.arange(n).unsqueeze(1).cuda(), q_sub.unsqueeze(1)], 1)
        hidden = torch.zeros(n, self.hidden_dim).cuda()
        time_1 = 0
        time_2 = 0

        for i in range(self.n_layer):
            t_1 = time.time()
            nodes, edges, old_nodes_new_idx = self.loader.get_neighbors(nodes.data.cpu().numpy(), mode)
            time_1 += time.time() - t_1
            t_2 = time.time()
            hidden = self.layers[i](q_sub, q_rel, hidden, edges, nodes.size(0), old_nodes_new_idx)
            h0 = torch.zeros(1, nodes.size(0), hidden.size(1)).cuda().index_copy_(1, old_nodes_new_idx, h0)
            hidden = self.dropout(hidden)
            hidden, h0 = self.gru(hidden.unsqueeze(0), h0)
            hidden = hidden.squeeze(0)

            if i < self.n_layer - 1:
                if self.increase:
                    hidde, bool_same_nodes = self.soft_to_hard(i, hidden, nodes, n_ent, n, old_nodes_new_idx, edges)
                else:
                    exit()

                nodes = nodes[bool_same_nodes]
                hidden = hidden[bool_same_nodes]
                h0 = h0[:, bool_same_nodes]

            time_2 += time.time() - t_2

        self.time_1 = time_1
        self.time_2 = time_2
        scores = self.W_final(hidden).squeeze(-1)
        scores_all = torch.zeros((n, n_ent)).cuda()
        scores_all[[nodes[:, 0], nodes[:, 1]]] = scores
        return scores_all



