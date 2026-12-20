import torch
from controlled.stacked_checkpoint_scoring_core import StackedCheckpoints
from controlled import stacked_checkpoint_scoring as execution
from controlled.native_paired_relative_context import augmented_query_features

class PairedRelativeStacked(StackedCheckpoints):
 def __init__(self,template,checkpoints,device):
  super().__init__(template,checkpoints,device)
  projection=template.node_context_projection
  assert projection[0].in_features==16 and projection[0].bias is None and not projection[1].elementwise_affine
  shape=(self.count,template.node_context_dim)
  self.weights['node_context_projection.1.weight']=torch.ones(shape,dtype=torch.float64,device=self.device)
  self.weights['node_context_projection.1.bias']=torch.zeros(shape,dtype=torch.float64,device=self.device)
  self.use_relative=template.use_relative_context
 def __call__(self,graph,relations):
  self.query_relations=relations;self.query_lengths=graph.batch_num_nodes;self.query_ids=graph.ndata['id']
  return super().__call__(graph,relations)
 def linear(self,x,name):
  if name=='node_context_projection.0':x=augmented_query_features(x,self.query_relations,self.query_lengths,self.query_ids,self.use_relative)
  return StackedCheckpoints.linear(self,x,name)

def score_checkpoints(*args,**kwargs):
 old=execution.StackedCheckpoints;execution.StackedCheckpoints=PairedRelativeStacked
 try:return execution.score_checkpoints(*args,**kwargs)
 finally:execution.StackedCheckpoints=old
