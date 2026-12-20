"""Complete latest model/optimizer/RNG checkpoint; no periodic backup service."""
from pathlib import Path
import torch

REQUIRED={'epoch','model','optimizer','job_sha256','history','shuffle_rng','torch_rng','cuda_rng','numpy_rng','python_rng'}

def validate(state,expected_job=None):
 assert REQUIRED.issubset(state) and isinstance(state['epoch'],int) and state['epoch']>=0
 if expected_job is not None:assert state['job_sha256']==expected_job
 assert state['model'] and state['optimizer']['param_groups']
 assert isinstance(state['shuffle_rng'],torch.Tensor) and state['shuffle_rng'].dtype==torch.uint8
 assert isinstance(state['torch_rng'],torch.Tensor) and state['torch_rng'].dtype==torch.uint8
 assert isinstance(state['cuda_rng'],list) and len(state['numpy_rng'])==5 and state['python_rng']
 history=state['history'];epochs=[r['epoch'] for r in history];assert epochs==sorted(set(epochs)) and all(e<=state['epoch'] for e in epochs)
 if state.get('training_kind','GNN')=='GNN':assert len(history)==state['epoch'] and (not history or epochs[-1]==state['epoch'])
 return state['epoch']

def save_full_state(path, state, final_epoch):
    path = Path(path)
    validate(state)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)
