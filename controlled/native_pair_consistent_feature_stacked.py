from controlled.stacked_checkpoint_scoring_core import StackedCheckpoints
from controlled.native_paired_relative_context_stacked import PairedRelativeStacked
from controlled.native_paired_relative_context import augmented_query_features
from controlled.native_pair_consistent_feature_ablation import mask_query_features
from controlled import stacked_checkpoint_scoring as execution
from controlled.paired_ablation_scoring_dispatch import score_checkpoints as parent_score,native_input_view
class RawFeatureStacked(PairedRelativeStacked):
 def __init__(self,template,checkpoints,device):
  super().__init__(template,checkpoints,device);assert not self.use_relative;self.variant=template.query_feature_ablation
 def linear(self,x,name):
  if name=='node_context_projection.0':
   x=augmented_query_features(x,self.query_relations,self.query_lengths,self.query_ids,False);x=mask_query_features(x,self.variant)
  return StackedCheckpoints.linear(self,x,name)
def score_checkpoints(inputs,template,checkpoints,*args,**kwargs):
 if not hasattr(template,'query_feature_ablation'):return parent_score(inputs,template,checkpoints,*args,**kwargs)
 old=execution.StackedCheckpoints;execution.StackedCheckpoints=RawFeatureStacked
 try:return execution.score_checkpoints(inputs,template,checkpoints,*args,**kwargs)
 finally:execution.StackedCheckpoints=old
