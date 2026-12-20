"""Train-only role counts with native GraIL initialization and bounded directions."""
import copy
import torch
from torch import nn
from model.dgl.graph_classifier import GraphClassifier
from controlled.node_role_encoder import NodeRoleGraphClassifier

def bounded_directions(context):
    if context.shape[-1]%2:raise ValueError('Expected outgoing/incoming relation counts')
    half=context.shape[-1]//2
    outgoing,incoming=context[...,:half],context[...,half:]
    return torch.cat([outgoing/(1+outgoing.sum(dim=-1,keepdim=True)),incoming/(1+incoming.sum(dim=-1,keepdim=True))],dim=-1)

class NativeBoundedNodeClassifier(NodeRoleGraphClassifier):
    def __init__(self,params,relation2id):
        if params.node_context_mode not in ['full','zero']:raise ValueError('Expected full/zero input control')
        d=int(params.original_drnl_dim);k=int(params.node_context_dim)
        p=copy.copy(params);p.inp_dim=d
        native=GraphClassifier(p,relation2id)
        # Additional construction draws no randomness from the native model's subsequent stream.
        with torch.random.fork_rng(devices=[]):
            super().__init__(params,relation2id)
            self.node_context_projection=nn.Sequential(nn.Linear(2*len(relation2id),k,bias=False),nn.LayerNorm(k,elementwise_affine=False),nn.GELU())
            first=self.gnn.layers[0]
            if first.has_attn:
                first.A=nn.Linear(2*(d+k)+2*first.attn_rel_emb_dim,d)
                first.B=nn.Linear(d,1)
            source=native.state_dict();target=self.state_dict()
            with torch.no_grad():
                for name,value in source.items():
                    dest=target[name]
                    if name=='gnn.layers.0.weight':
                        dest.zero_();dest[:,:d].copy_(value)
                    elif name=='gnn.layers.0.self_loop_weight':
                        dest.zero_();dest[:d].copy_(value)
                    elif name=='gnn.layers.0.A.weight':
                        dest.zero_();dest[:,:d].copy_(value[:,:d]);dest[:,d+k:d+k+d].copy_(value[:,d:2*d]);dest[:,2*(d+k):].copy_(value[:,2*d:])
                    else:
                        if dest.shape!=value.shape:raise ValueError('Unexpected native tensor shape: '+name)
                        dest.copy_(value)
        self.architecture_version='native_preserved_bounded_context_v1'
        self.context_normalization='out_in_logcount_divide_one_plus_direction_sum_v1'
        self.native_attention_hidden_dim=d
        # Raw inputs retain the original, already audited feature schema.
        self.feature_schema='DRNL_plus_query_edge_removed_support_relation_counts_v1'

    def forward(self,data):
        graph,relations=data;feat=graph.ndata['feat']
        if feat.shape[1]!=self.raw_input_dim:raise ValueError('Incomplete raw support-count features')
        context=feat[:,self.original_drnl_dim:]
        if bool(torch.any(context<0)) or not bool(torch.isfinite(context).all()):raise ValueError('Invalid support counts')
        if self.node_context_mode=='zero' and bool(torch.any(context!=0)):raise ValueError('Nonzero inputs in the zero control')
        local=graph.local_var();context=bounded_directions(context)
        local.ndata['feat']=torch.cat([feat[:,:self.original_drnl_dim],self.node_context_projection(context)],dim=1)
        return GraphClassifier.forward(self,(local,relations))
