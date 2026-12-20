"""GPU backbone evaluation and the actual bounded root-head scoring function."""
import copy,time
import numpy as np,torch
from controlled.frozen_root_context_head import extract_sparse_root_inputs
from controlled.native_pair_consistent_feature_stacked import score_checkpoints as base_score
from controlled.numeric_input_loader import sha256

def score_checkpoints(inputs,template,checkpoints,device='cuda:0'):
    started=time.time();assert template.context_head_scope=='all_queries';assert sha256(template.parent_checkpoint)==template.parent_checkpoint_sha256
    parent=torch.load(template.parent_checkpoint,map_location='cpu')
    states=[]
    for path in checkpoints:
        state=torch.load(path,map_location='cpu')
        assert all(torch.equal(state['base.'+k],v) for k,v in parent.items()),'Frozen backbone mismatch'
        states.append({k[len('head.'):]:v for k,v in state.items() if k.startswith('head.')})
    base,timing=base_score(inputs,template.base,[template.parent_checkpoint],device)
    features,gate=extract_sparse_root_inputs(inputs,template.original_drnl_dim,template.query_feature_ablation,device)
    x=torch.as_tensor(features,device=device,dtype=torch.float64);m=torch.ones(len(gate),device=device,dtype=torch.float64);s=torch.as_tensor(base[0],device=device,dtype=torch.float64)
    output=[]
    with torch.no_grad():
        for state in states:
            head=copy.deepcopy(template.head).double().to(device).eval();head.load_state_dict(state)
            output.append(head(x,m,s).cpu().numpy())
    result=np.stack(output);assert np.isfinite(result).all()
    return result,dict(device=device,seconds=time.time()-started,execution='one_frozen_GNN_plus_bounded_global_context_head_float64',backbone=timing)
