"""Two actual modules: relative context augmentation and paired TRAIN masking."""
import numpy as np
import torch
from torch import nn
from model.dgl.graph_classifier import GraphClassifier
from controlled.native_stable_query_context import NativeStableQueryContextClassifier
from controlled.native_query_context import query_context_features

def augmented_query_features(context,relations,lengths,ids,relative=True,query_keep=None):
 raw=query_context_features(context,relations,lengths,ids)
 lengths=torch.as_tensor(lengths,device=raw.device,dtype=torch.long)
 batch=torch.repeat_interleave(torch.arange(len(lengths),device=raw.device),lengths)
 if query_keep is not None:
  keep=query_keep.index_select(-2,batch)
  raw=torch.cat([raw[...,:2]*keep,raw[...,2:]],dim=-1)
 if relative:
  totals=raw.new_zeros((*raw.shape[:-2],len(lengths),8));totals.index_add_(-2,batch,raw)
  means=totals/lengths.reshape((1,)*(raw.ndim-2)+(len(lengths),1))
  centered=raw-means.index_select(-2,batch)
 else:centered=torch.zeros_like(raw)
 return torch.cat([raw,centered],dim=-1)

class NativePairedRelativeContextClassifier(NativeStableQueryContextClassifier):
 def __init__(self,params,relation2id):
  super().__init__(params,relation2id)
  with torch.random.fork_rng(devices=[]):
   self.node_context_projection=nn.Sequential(nn.Linear(16,self.node_context_dim,bias=False),nn.LayerNorm(self.node_context_dim,eps=1.,elementwise_affine=False),nn.GELU())
  self.use_relative_context=bool(params.use_relative_context)
  self.pair_context_masking=bool(params.pair_context_masking)
  self.query_feature_dropout_p=float(getattr(params,'query_feature_dropout_p',.5))
  self.projected_context_input_dim=16
  self.architecture_version='native_preserved_paired_raw_relative_context16_v1'
 def forward(self,data):
  graph,relations=data;feat=graph.ndata['feat'];context=feat[:,self.original_drnl_dim:]
  if feat.shape[1]!=self.raw_input_dim or bool(torch.any(context<0)) or not bool(torch.isfinite(context).all()):raise ValueError('Invalid TRAIN-support context')
  keep=None
  if self.training and self.query_feature_dropout_p:
   probability=1-self.query_feature_dropout_p
   keep=torch.as_tensor(np.random.binomial(1,probability,size=(len(graph.batch_num_nodes),1))/probability,dtype=context.dtype,device=context.device)
  features=augmented_query_features(context,relations,graph.batch_num_nodes,graph.ndata['id'],self.use_relative_context,keep)
  local=graph.local_var();local.ndata['feat']=torch.cat([feat[:,:self.original_drnl_dim],self.node_context_projection(features)],dim=1)
  return GraphClassifier.forward(self,(local,relations))
