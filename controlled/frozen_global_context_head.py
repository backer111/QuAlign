"""Required runtime helpers extracted verbatim from the frozen source; see evidence manifest."""
import torch
from controlled.frozen_root_context_head import FrozenRootContextModel, root_inputs

class FrozenGlobalContextModel(FrozenRootContextModel):
    def __init__(self,base,head):
        super().__init__(base,head)
        self.context_head_scope='all_queries'
        self.architecture_version='frozen_query8_backbone_bounded_global_context_head_v1'
    def forward(self,data):
        graph,relations=data
        features,gate=root_inputs(graph,relations,self.original_drnl_dim,self.query_feature_ablation)
        with torch.no_grad():base=self.base(data).reshape(-1)
        return self.head(features,torch.ones_like(gate),base).reshape(-1,1)
