"""Required runtime helpers extracted verbatim from the frozen source; see evidence manifest."""
import numpy as np
import torch
from torch import nn
from controlled.native_query_context import query_context_features
from controlled.native_pair_consistent_feature_ablation import mask_query_features

def root_inputs(graph,relations,original_drnl_dim,variant='full'):
    context=graph.ndata['feat'][:,original_drnl_dim:]
    raw=query_context_features(context,relations,graph.batch_num_nodes,graph.ndata['id'])
    raw=mask_query_features(raw,variant)
    ids=graph.ndata['id'].reshape(-1)
    h=(ids==1).nonzero().reshape(-1);t=(ids==2).nonzero().reshape(-1)
    roots=torch.cat([raw[h],raw[t]],dim=-1)
    degree=graph.in_degrees().to(ids.device)
    gate=((degree[h]==0)|(degree[t]==0)).to(raw)
    return roots,gate

class BoundedRootHead(nn.Module):
    def __init__(self,center,scale,bound,hidden=32):
        super().__init__()
        self.register_buffer('base_center',torch.tensor(float(center)))
        self.register_buffer('base_scale',torch.tensor(float(scale)))
        self.bound=float(bound)
        self.network=nn.Sequential(nn.Linear(17,hidden),nn.GELU(),nn.Linear(hidden,1))
        nn.init.zeros_(self.network[-1].weight);nn.init.zeros_(self.network[-1].bias)
    def forward(self,features,gate,base):
        confidence=(base-self.base_center)/self.base_scale.clamp_min(1e-6)
        inputs=torch.cat([features,confidence[...,None]],dim=-1)
        correction=self.bound*torch.tanh(self.network(inputs).squeeze(-1))
        return base+gate*correction

class FrozenRootContextModel(nn.Module):
    def __init__(self,base,head):
        super().__init__();self.base=base;self.head=head
        self.params=base.params;self.relation2id=base.relation2id
        self.original_drnl_dim=base.original_drnl_dim
        self.query_feature_ablation=base.query_feature_ablation
        self.raw_input_dim=base.raw_input_dim
        self.architecture_version='frozen_query8_backbone_bounded_zero_indegree_root_head_v1'
        for p in self.base.parameters():p.requires_grad_(False)
        self.base.eval()
    def train(self,mode=True):
        super().train(mode);self.base.eval();return self
    def forward(self,data):
        graph,relations=data
        features,gate=root_inputs(graph,relations,self.original_drnl_dim,self.query_feature_ablation)
        with torch.no_grad():base=self.base(data).reshape(-1)
        return self.head(features,gate,base).reshape(-1,1)

def extract_sparse_root_inputs(inputs,original_drnl_dim,variant='full',device='cpu'):
    from controlled.stacked_checkpoint_scoring import ArrayBatch
    features=[];gates=[]
    with torch.no_grad():
        for a in range(0,len(inputs.graphs),256):
            b=min(a+256,len(inputs.graphs));g=ArrayBatch(inputs.arrays,a,b)
            g.ndata['feat']=g.ndata['feat'].double().to(device)
            g.ndata['id']=g.ndata['id'].to(device);g.degree=g.degree.to(device)
            relation=torch.as_tensor(np.asarray(inputs.relations[a:b]),device=device,dtype=torch.long)
            x,m=root_inputs(g,relation,original_drnl_dim,variant)
            features.append(x.cpu().numpy());gates.append(m.cpu().numpy())
    return np.concatenate(features)[inputs.inverse],np.concatenate(gates)[inputs.inverse]
