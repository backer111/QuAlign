"""Shared, inspectable candidate generation and position-independent ranking."""
from pathlib import Path
import json, hashlib
import numpy as np

def read_triples(path):
    rows=[]
    for i,line in enumerate(Path(path).read_text().splitlines(),1):
        if not line.strip(): continue
        row=tuple(line.split())
        if len(row)!=3: raise ValueError('Malformed triple at %s:%d'%(path,i))
        rows.append(row)
    return rows

def sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def average_ranks(scores):
    scores=np.asarray(scores)
    if scores.ndim==1:scores=scores[None,:]
    if scores.ndim!=2 or not np.isfinite(scores).all():
        raise ValueError('Every candidate must have one finite score; evaluation cannot skip failures')
    positive=scores[:,[0]]
    return 1+(scores>positive).sum(1)+((scores==positive).sum(1)-1)/2.

def metrics(ranks):
    ranks=np.asarray(ranks,dtype=float)
    return {'mrr':float(np.mean(1/ranks)),**{'hits@%d'%k:float(np.mean(ranks<=k)) for k in [1,3,5,10]},'queries':int(len(ranks))}

def generate_candidates(root,dataset,split,seed,total=50):
    root=Path(root);folder=root/'data'/dataset
    files={s:folder/(s+'.txt') for s in ['train','valid','test']}
    raw={s:read_triples(p) for s,p in files.items()}
    entities=sorted({e for rows in raw.values() for h,r,t in rows for e in [h,t]})
    relations=sorted({r for rows in raw.values() for h,r,t in rows})
    e2i={v:i for i,v in enumerate(entities)};r2i={v:i for i,v in enumerate(relations)}
    known=set().union(*[set(v) for v in raw.values()]);rng=np.random.RandomState(seed)
    queries=[];sides=[];source_indices=[]
    for qi,(h,r,t) in enumerate(raw[split]):
        for side in ['head','tail']:
            allowed=[e for e in entities if (e!=t and (h,r,e) not in known)] if side=='tail' else [e for e in entities if (e!=h and (e,r,t) not in known)]
            # Self loops are excluded for parity with GraIL's sampled protocol.
            allowed=[e for e in allowed if e!=(h if side=='tail' else t)]
            if len(allowed)<total-1:raise ValueError('Insufficient unique negatives: %s/%s/%d'%(dataset,side,qi))
            chosen=rng.choice(len(allowed),total-1,replace=False)
            triples=[(h,r,t)]+([(h,r,allowed[j]) for j in chosen] if side=='tail' else [(allowed[j],r,t) for j in chosen])
            assert len(set(triples))==total
            assert all(x not in known for x in triples[1:])
            queries.append([[e2i[a],e2i[b],r2i[c]] for a,c,b in triples]);sides.append(side);source_indices.append(qi)
    out=root/'controlled/candidates';out.mkdir(parents=True,exist_ok=True)
    stem='%s_%s_s%d_n%d'%(dataset,split,seed,total)
    array_path=out/(stem+'.npz');meta_path=out/(stem+'.json')
    meta={'schema':1,'dataset':dataset,'split':split,'seed':seed,'total_candidates':total,'negatives':total-1,'entities':entities,'relations':relations,'sides':sides,'source_indices':source_indices,'data_sha256':{s:sha256(p) for s,p in files.items()},'graph_edges':'train.txt only','filtering':'train+valid+test known truths used solely to filter negatives','rank':'average among exactly equal scores; no positional advantage'}
    if array_path.exists():
        old=json.loads(meta_path.read_text());assert old==meta,'Candidate metadata changed; use a new protocol version'
        assert np.array_equal(np.load(array_path)['triples'],np.asarray(queries,dtype=np.int32))
    else:
        np.savez_compressed(array_path,triples=np.asarray(queries,dtype=np.int32));meta_path.write_text(json.dumps(meta,indent=2))
    return array_path,meta_path
