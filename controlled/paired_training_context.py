"""TRAIN pair-consistent role counts; native GraIL subgraphs remain unchanged."""
import types
import numpy as np
import torch
from controlled.role_context import RelationProfiles

def paired_node_context_features(profiles,nodes,positive,query,mode='full'):
 nodes=np.asarray(nodes,dtype=np.int64);counts=profiles.counts[nodes].copy()
 # One common background excludes the original positive for both members
 # of the ranking pair; any queried support edge is also excluded once.
 for head,tail,relation in {tuple(map(int,positive)),tuple(map(int,query))}:
  multiplicity=float(profiles.adjacency[relation][head,tail])
  if multiplicity:
   counts[nodes==head,relation]-=multiplicity
   counts[nodes==tail,profiles.num_relations+relation]-=multiplicity
 if np.any(counts < -1e-5):raise ValueError('Pair-consistent support subtraction became negative')
 features=np.log1p(np.maximum(counts,0)).astype(np.float32)
 if mode=='zero':features.fill(0)
 return features

def attach_pair_consistent_training_context(dataset,mode='full'):
 if hasattr(dataset,'node_context_profiles'):raise ValueError('Context already attached')
 profiles=RelationProfiles(dataset.ssp_graph);original=dataset._prepare_subgraphs;original_dim=dataset.n_feat_dim
 parent=type(dataset)
 class PairedContextDataset(parent):
  def __getitem__(self,index):
   self._paired_context_positive=None
   try:return super().__getitem__(index)
   finally:self._paired_context_positive=None
 dataset.__class__=PairedContextDataset
 dataset._paired_context_positive=None
 def prepare(self,nodes,relation,labels):
  if self._paired_context_positive is None:self._paired_context_positive=(int(nodes[0]),int(nodes[1]),int(relation))
  graph=original(nodes,relation,labels)
  features=paired_node_context_features(profiles,nodes,self._paired_context_positive,(int(nodes[0]),int(nodes[1]),int(relation)),mode)
  graph.ndata['feat']=torch.cat([graph.ndata['feat'],torch.from_numpy(features).to(graph.ndata['feat'].device)],dim=1)
  self.n_feat_dim=graph.ndata['feat'].shape[1];return graph
 dataset._prepare_subgraphs=types.MethodType(prepare,dataset)
 dataset.node_context_profiles=profiles;dataset.node_context_mode=mode;dataset.original_drnl_dim=original_dim;dataset.n_feat_dim=original_dim+2*profiles.num_relations
 return dataset
