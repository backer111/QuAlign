"""Shared exact candidate graphs; GraIL consumes only their native DRNL channels."""
from types import SimpleNamespace
import numpy as np
from controlled.train import FrozenGraphs
from controlled.native_paired_relative_context_stacked import score_checkpoints as paired_score
from controlled.stacked_checkpoint_scoring import score_checkpoints as native_score
class NativeGraphs:
 def __init__(self,graphs,dimension):self.graphs=graphs;self.dimension=dimension
 def __len__(self):return len(self.graphs)
 def __getitem__(self,index):
  if isinstance(index,slice):return [self[i] for i in range(*index.indices(len(self)))]
  graph=FrozenGraphs.copy_graph(self.graphs[index]);graph.ndata['feat']=graph.ndata['feat'][:,:self.dimension];return graph
def native_input_view(inputs,dimension):
 arrays=dict(inputs.arrays);mask=np.asarray(arrays['feature_columns'])<dimension
 prefix=np.r_[np.int64(0),np.cumsum(mask,dtype=np.int64)]
 arrays['feature_offsets']=prefix[np.asarray(arrays['feature_offsets'])]
 arrays['feature_columns']=np.asarray(arrays['feature_columns'])[mask]
 arrays['feature_values']=np.asarray(arrays['feature_values'])[mask]
 arrays['feature_dimension']=np.asarray([dimension],dtype=np.int64)
 return SimpleNamespace(graphs=NativeGraphs(inputs.graphs,dimension),arrays=arrays,relations=inputs.relations,inverse=inputs.inverse)
def score_checkpoints(inputs,template,checkpoints,*args,**kwargs):
 return (paired_score if hasattr(template,'use_relative_context') else native_score)(inputs,template,checkpoints,*args,**kwargs)
