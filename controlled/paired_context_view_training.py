"""Same inference model; pair-consistent stochastic context views in TRAIN."""
import numpy as np
import torch
from model.dgl.graph_classifier import GraphClassifier
from controlled.native_pair_consistent_feature_ablation import NativePairConsistentFeatureAblationClassifier,mask_query_features
from controlled.native_paired_relative_context import augmented_query_features

class PairedContextViewClassifier(NativePairConsistentFeatureAblationClassifier):
 def __init__(self,params,relation2id):
  super().__init__(params,relation2id)
  self.full_view_probability=float(params.full_view_probability)
  assert 0<self.full_view_probability<=1
  self._paired_view_cache=None;self.completed_training_pairs=0
  self.load_state_dict(torch.load(params.view_parent_checkpoint,map_location='cpu'),strict=True)
  self.architecture_version='native_raw_query8_paired_stochastic_view_TRAIN_v2'
 def pair_masks(self,count,device,dtype):
  if self._paired_view_cache is None:
   u=np.random.uniform(size=count);q=np.ones(count);p=np.ones(count)
   if self.query_feature_ablation=='full':
    q[u>=self.full_view_probability+(1-self.full_view_probability)/2]=0
    p[(u>=self.full_view_probability)&(u<self.full_view_probability+(1-self.full_view_probability)/2)]=0
   assert np.all(q+p>=1)
   keep=np.ones(count)
   if self.query_feature_dropout_p:
    probability=1-self.query_feature_dropout_p
    keep=np.random.binomial(1,probability,size=count)/probability
   if self.query_feature_ablation=='without_alignment':keep[:]=1
   else:keep[p==0]=1
   masks=(torch.as_tensor((q*keep)[:,None],device=device,dtype=dtype),torch.as_tensor(p[:,None],device=device,dtype=dtype))
   self._paired_view_cache=masks;return masks
  masks=self._paired_view_cache;assert masks[0].shape[0]==count,'Expected one fixed TRAIN negative per positive'
  self._paired_view_cache=None;self.completed_training_pairs+=1;return masks
 def forward(self,data):
  if not self.training:
   assert self._paired_view_cache is None,'Incomplete TRAIN positive/negative pair'
   return NativePairConsistentFeatureAblationClassifier.forward(self,data)
  graph,relations=data;feat=graph.ndata['feat'];context=feat[:,self.original_drnl_dim:]
  if feat.shape[1]!=self.raw_input_dim or bool(torch.any(context<0)) or not bool(torch.isfinite(context).all()):raise ValueError('Invalid TRAIN-support context')
  query_keep,profile_keep=self.pair_masks(len(graph.batch_num_nodes),context.device,context.dtype)
  features=augmented_query_features(context,relations,graph.batch_num_nodes,graph.ndata['id'],False,query_keep)
  features=mask_query_features(features,self.query_feature_ablation)
  lengths=torch.as_tensor(graph.batch_num_nodes,dtype=torch.long,device=context.device)
  batch=torch.repeat_interleave(torch.arange(len(lengths),device=context.device),lengths)
  features=torch.cat([features[...,:4],features[...,4:8]*profile_keep[batch],features[...,8:]],dim=-1)
  local=graph.local_var();local.ndata['feat']=torch.cat([feat[:,:self.original_drnl_dim],self.node_context_projection(features)],dim=1)
  return GraphClassifier.forward(self,(local,relations))
