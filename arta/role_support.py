"""TRAIN-only role evidence added to frozen QRA scores. No entity parameter table."""
import torch
from torch.nn.functional import normalize

def role_evidence(encoded, candidates, entity_count, relation_count):
    """IDs are a temporary matrix index. Unseen entities have a zero role vector."""
    device = torch.device('cuda:0')
    n,r = entity_count, relation_count
    def gather(rows):
        h,t,k = torch.as_tensor(rows,dtype=torch.long,device=device).T
        return torch.cat([h,t]), torch.cat([k,k+r])
    src, rel = gather(encoded)
    # integer counts are accumulated on support triples only
    counts = torch.bincount(src*(2*r)+rel,minlength=n*2*r).reshape(n,2*r).double()
    active = (counts>0).double()
    freq = active.sum(0)
    idf = torch.log1p(active.any(1).sum()/(1+freq))
    profile = normalize(torch.log1p(counts)*idf,dim=1)
    # Compare an endpoint with the profiles of other training endpoints
    # in this same directed role. Leave out its own profile in the mean.
    role_sum = active.T@profile
    ii,jj = gather(candidates)
    def pair(x):
        a,b = x.chunk(2)
        return a+b
    strength = torch.log1p(counts[ii,jj])
    # Compute cosine using matrix identities so memory scales with graph size.
    norms = profile.square().sum(1)[ii]
    raw = (profile@role_sum.T)[ii,jj]
    seen = active[ii,jj]
    denom = (role_sum.square().sum(1)[jj]-2*raw*seen+seen*norms).clamp_min(1e-20).sqrt()
    agreement = torch.where(freq[jj]>seen, (raw-seen*norms)/denom, torch.zeros_like(raw))
    degree = torch.stack([counts[:,:r].sum(1), counts[:,r:].sum(1)],1)
    concentration = strength-0.5*torch.log1p(degree[ii,jj//r])
    return {'count':pair(strength),'specificity':pair(concentration),'type':pair(agreement),'combined':pair(agreement+0.25*concentration)}



@torch.no_grad()
def correct(parent, target, candidates, meta, support):
    import numpy as np
    from controlled.protocol import read_triples
    ent = {name:i for i,name in enumerate(meta["entities"])}
    rel = {name:i for i,name in enumerate(meta["relations"])}
    train = np.array([(ent[h],ent[t],rel[r]) for h,r,t in read_triples(support)])
    z = dict(np.load(parent,allow_pickle=False))
    links = np.load(candidates,allow_pickle=False)["triples"].reshape(-1,3)
    unique,ix,inv = np.unique(links,axis=0,return_index=True,return_inverse=True)
    raw = z["raw_scores"].reshape(-1)
    assert np.array_equal(raw,raw[ix][inv])
    prior = role_evidence(train,unique,len(ent),len(rel))["combined"]
    updated = torch.as_tensor(raw[ix],device="cuda",dtype=torch.double)+18*prior
    z["raw_scores"] = updated.cpu().numpy()[inv]
    _,z["input_indices"] = np.unique(np.column_stack((z["input_indices"].reshape(-1),prior.cpu().numpy()[inv])),axis=0,return_inverse=True)
    np.savez_compressed(target,**z)
