"""Raw query8 context; pair masking is common. Remove two actual feature groups."""
import numpy as np
import torch
from model.dgl.graph_classifier import GraphClassifier
from controlled.native_paired_relative_context import NativePairedRelativeContextClassifier,augmented_query_features
def mask_query_features(features,variant):
 if variant=='full':return features
 if variant=='without_relation':return torch.cat([torch.zeros_like(features[...,:2]),features[...,2:]],dim=-1)
 if variant=='without_alignment':return torch.cat([features[...,:4],torch.zeros_like(features[...,4:8]),features[...,8:]],dim=-1)
 raise ValueError('Unknown raw query8 ablation')
class NativePairConsistentFeatureAblationClassifier(NativePairedRelativeContextClassifier):
 def __init__(self,params,relation2id):
  assert not params.use_relative_context and params.pair_context_masking
  super().__init__(params,relation2id)
  self.query_feature_ablation=params.query_feature_ablation
  self.architecture_version='native_preserved_raw_query8_pair_consistent_feature_ablation_v1'
 def forward(self,data):
  graph,relations=data;feat=graph.ndata['feat'];context=feat[:,self.original_drnl_dim:]
  if feat.shape[1]!=self.raw_input_dim or bool(torch.any(context<0)) or not bool(torch.isfinite(context).all()):raise ValueError('Invalid TRAIN-support context')
  keep=None
  if self.training and self.query_feature_dropout_p:
   probability=1-self.query_feature_dropout_p
   keep=torch.as_tensor(np.random.binomial(1,probability,size=(len(graph.batch_num_nodes),1))/probability,dtype=context.dtype,device=context.device)
  features=augmented_query_features(context,relations,graph.batch_num_nodes,graph.ndata['id'],False,keep)
  features=mask_query_features(features,self.query_feature_ablation)
  local=graph.local_var();local.ndata['feat']=torch.cat([feat[:,:self.original_drnl_dim],self.node_context_projection(features)],dim=1)
  return GraphClassifier.forward(self,(local,relations))
