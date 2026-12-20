from arta.frozen import load_pool
"""QRT-only inputs, matched candidates and independently checked metrics."""
from pathlib import Path
from collections import OrderedDict
import hashlib,json,os,pickle,random,struct,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'baselines'
OUTPUT=ROOT/'runs/baselines/results'
sys.path.insert(0,str(ROOT))

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def json_atomic(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temporary=path.with_name(path.name+'.tmp.'+str(os.getpid()))
 temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False));temporary.replace(path)

def freeze_json(path,value):
 path=Path(path)
 if path.exists():assert json.loads(path.read_text())==value,'Frozen configuration changed: '+str(path)
 else:json_atomic(path,value)

def seed_all(seed=2026):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
 torch.backends.cudnn.deterministic=True

def rng_state():
 return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())

def restore_rng(state):
 random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch']);torch.cuda.set_rng_state_all(state['cuda'])

def torch_atomic(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
 torch.save(value,tmp);tmp.replace(path)

def load_training(dataset):
 from controlled.protocol import read_triples
 raw=read_triples(ROOT/'data'/dataset/'train.txt')
 entities=sorted({e for h,r,t in raw for e in (h,t)});relations=sorted({r for h,r,t in raw})
 ei={s:i for i,s in enumerate(entities)};ri={s:i for i,s in enumerate(relations)}
 triples=np.array([[ei[h],ei[t],ri[r]] for h,r,t in raw],np.int32)
 assert len(set(map(tuple,triples.tolist())))==len(triples)
 return entities,relations,triples

def training_negatives(triples,nentities,seed=2026):
 rng=np.random.RandomState(seed);known=set(map(tuple,triples.tolist()));result=[]
 for h,t,r in triples:
  for attempt in range(100000):
   e=int(rng.randint(nentities));side=int(rng.randint(2))
   row=(e,int(t),int(r)) if side==0 else (int(h),e,int(r))
   if row[0]!=row[1] and row not in known:result.append(row);break
  else:raise ValueError('Training negative pool empty')
 values=np.array(result,np.int32);assert not any(tuple(row) in known for row in values)
 return values

def candidate_input(dataset,scene,split,relations):
 directory=BASE/'inputs'/dataset/scene/split
 certificate=load_pool(directory);path=directory/'candidates.npz'
 assert sha(path)==certificate['candidate_sha256'] and not any(certificate['isolation_counts'].values())
 meta=certificate['source_metadata'];assert meta['dataset']==dataset+('_ind' if scene=='inductive' else '')
 assert certificate['support_sha256']==sha(ROOT/certificate['support_file'])
 with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
 mapping={r:i for i,r in enumerate(relations)}
 assert set(meta['relations'])<=set(relations),'Unseen relation cannot be silently discarded'
 remap=np.array([mapping[r] for r in meta['relations']],np.int32)
 model_triples=arrays['triples'].copy();model_triples[:,2]=remap[model_triples[:,2]]
 return arrays,model_triples,certificate

def score_archive(path,arrays):
 from controlled.independent_node_ragged_metrics import calculate
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+'.tmp.'+str(os.getpid())+'.npz');np.savez_compressed(tmp,**arrays);tmp.replace(path)
 result=calculate(path)
 # A second independent implementation catches direction, tie and grouping errors.
 from sklearn.metrics import average_precision_score,roc_auc_score
 scores=np.round(arrays['raw_scores'],8);offsets=arrays['offsets'];ranks=[]
 for a,b in zip(offsets[:-1],offsets[1:]):
  g=scores[a:b];ranks.append(1+int((g>g[0]).sum())+.5*(int((g==g[0]).sum())-1))
 ranks=np.asarray(ranks)
 assert abs(result['metrics']['MRR']-np.mean(1/ranks))<1e-12
 for k in (1,3,5,10):assert abs(result['metrics']['Hits@%d'%k]-np.mean(ranks<=k))<1e-12
 binary=scores[np.r_[arrays['binary_positive_indices'],arrays['binary_negative_indices']]];labels=arrays['binary_labels']
 assert abs(result['metrics']['AP']-average_precision_score(labels,binary))<1e-12
 assert abs(result['metrics']['ROC-AUC']-roc_auc_score(labels,binary))<1e-12
 result.update(raw_scores_sha256=sha(path),independent_metrics_agree=True)
 return result
