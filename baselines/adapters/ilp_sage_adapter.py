from settings import WORK, RESULT, PHASE, SCENES_TEST, schedule, selected
"""Original provided ILP-SAGE class with a TRAIN-only, two-layer sampling adapter."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,sys,time
import numpy as np
import torch
from common_protocol import *
import dgl
assert dgl.__version__=='0.6.1'

def original_model():
 p=ROOT/'baselines/upstream/ILP_SAGE-main/src/model.py'
 spec=importlib.util.spec_from_file_location('official_ilp_sage',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module.GraphSAGE(64).cuda(),p

def features(dataset,entities):
 # Random node features, not trained or semantic entity embeddings. Stable across
 # candidate vocab extensions; no held-out edges, labels or scores are consulted.
 values=[]
 for entity in entities:
  key=('2026|'+dataset+'|'+entity).encode();seed=int.from_bytes(hashlib.sha256(key).digest()[:4],'little')
  values.append(np.random.RandomState(seed).standard_normal(64).astype(np.float32))
 return torch.from_numpy(np.asarray(values))

def support_graph(dataset,entities):
 from controlled.protocol import read_triples
 ei={e:i for i,e in enumerate(entities)};rows=read_triples(ROOT/'data'/dataset/'train.txt')
 src=np.array([ei[h] for h,r,t in rows],np.int64);dst=np.array([ei[t] for h,r,t in rows],np.int64)
 return dgl.graph((src,dst),num_nodes=len(entities)),src,dst

def train_batch(model,opt,graph,node_features,pairs,positive_count,excluded,seed):
 dgl.seed(seed);dgl.random.seed(seed)
 mask=np.ones(graph.num_edges(),bool);mask[excluded]=False
 context=dgl.edge_subgraph(graph,torch.from_numpy(np.flatnonzero(mask)),preserve_nodes=True)
 seeds=torch.from_numpy(np.unique(pairs.reshape(-1)));blocks=[]
 for fanout in reversed([15,10]):
  frontier=dgl.sampling.sample_neighbors(context,seeds,fanout,edge_dir='in',replace=False)
  block=dgl.to_block(frontier,seeds);seeds=block.srcdata[dgl.NID];blocks.insert(0,block)
 inputs=blocks[0].srcdata[dgl.NID];outputs=blocks[-1].dstdata[dgl.NID].numpy()
 lookup=np.full(graph.num_nodes(),-1,np.int64);lookup[outputs]=np.arange(len(outputs))
 positions=lookup[pairs];assert np.all(positions>=0)
 emb=model([block.to('cuda') for block in blocks],node_features[inputs].cuda())
 index=torch.from_numpy(positions).cuda();logits=model.predictor(emb[index[:,0]]*emb[index[:,1]]).reshape(-1)
 labels=torch.cat([torch.ones(positive_count),torch.zeros(len(pairs)-positive_count)]).cuda()
 loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,labels)
 assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 return float(loss.detach())

@torch.no_grad()
def score(model,dataset,scene,split,relations):
 arrays,triples,certificate=candidate_input(dataset,scene,split,relations)
 meta=certificate['source_metadata'];graph,_,_=support_graph(meta['dataset'],meta['entities'])
 x=features(meta['dataset'],meta['entities']).cuda();g=graph.to('cuda');model.eval();embedding=model([g,g],x)
 # Official predictor is symmetric and relation-agnostic. Deduplicate exactly
 # these complete model inputs rather than inventing relation-conditioned scores.
 pairs,inverse=np.unique(np.sort(triples[:,:2],axis=1),axis=0,return_inverse=True)
 outputs=[]
 for start in range(0,len(pairs),16384):
  index=torch.from_numpy(pairs[start:start+16384].astype(np.int64)).cuda()
  outputs.append(model.predictor(embedding[index[:,0]]*embedding[index[:,1]]).reshape(-1).cpu().numpy().astype(np.float64))
 raw=np.concatenate(outputs)[inverse];count=len(arrays['binary_positive_indices'])
 return dict(raw_scores=raw,input_indices=inverse,source_indices=np.array(meta['source_indices']),offsets=arrays['offsets'],
  binary_positive_indices=arrays['binary_positive_indices'],binary_negative_indices=arrays['binary_negative_indices'],binary_labels=np.r_[np.ones(count),np.zeros(count)]),certificate

def run(dataset,smoke=False):
 seed_all();entities,relations,positive=load_training(dataset);graph,src,dst=support_graph(dataset,entities);x=features(dataset,entities)
 model,source=original_model();opt=torch.optim.Adam(model.parameters(),lr=.01)
 run_dir=WORK/'ILP-SAGE'/dataset;run_dir.mkdir(parents=True,exist_ok=True)
 config=dict(method='ILP-SAGE',dataset=dataset,source='https://github.com/mohammadRahimi1993/ILP_SAGE',source_model_sha256=sha(source),
  adapter_sha256=sha(Path(__file__)),common_protocol_sha256=sha(Path(__file__).with_name('common_protocol.py')),
  protocol_sha256=sha(BASE/'inputs/protocol_manifest.json'),seed=2026,epochs=schedule('ILP-SAGE',dataset)[0],batch_size=256,lr=.01,
  feature_dimension=64,hidden_dimension=16,aggregation='mean',layers=2,train_fanouts=[15,10],eval_fanouts=[-1,-1],
  selection_metric='VALID MRR',tie_break='earlier epoch',train_support_sha256=sha(ROOT/'data'/dataset/'train.txt'),
  original_model_source_unchanged=True,relation_conditioned=False,shuffle=False,training_negative_ratio=1,
  random_feature_distribution='standard normal; stable TRAIN-only identity keyed seed2026',
  adapter_changes=['Replaced GraphBolt loader; TRAIN-only support; excluded positive seed edges',
   'Two sampling blocks matching the provided two GraphSAGE layers and QRT2-hop setting; original config supplies three fanouts',
   'TRAIN-entity tail corruption filtered against TRAIN truths','Shared frozen candidates,mean ties,balanced classification',
   'Stable random node features across held-out candidate vocab extensions; no external prior'],
  runtime=dict(torch=torch.__version__,dgl=dgl.__version__))
 edge_ids={}
 for i,pair in enumerate(zip(src,dst)):edge_ids.setdefault(tuple(pair),[]).append(i)
 known=set(map(tuple,positive.tolist()))
 def step(batch,epoch,step_index):
  negative=[]
  for h,t,r in batch:
   for attempt in range(100000):
    target=np.random.randint(len(entities))
    if h!=target and (int(h),int(target),int(r)) not in known:negative.append((h,target));break
   else:raise ValueError('No valid TRAIN negative')
  pos_pairs=batch[:,:2];pairs=np.r_[pos_pairs,np.asarray(negative)]
  excluded=np.array(sorted({eid for pair in map(tuple,pos_pairs) for eid in edge_ids.get(pair,[])}),np.int64)
  return train_batch(model,opt,graph,x,pairs,len(batch),excluded,2026+epoch*100000+step_index)
 def progress(value):
  item=dict(method='ILP-SAGE',dataset=dataset,pid=os.getpid(),updated=time.time(),**value);json_atomic(run_dir/'progress.json',item);print(json.dumps(item),flush=True)
 if PHASE=='test':
  from settings import selected as read_frozen
  for scene in SCENES_TEST:
   dest=RESULT/'ILP-SAGE'/dataset/scene
   choice=read_frozen(dest)
   model.load_state_dict(torch.load(ROOT/choice['model_file'],map_location='cpu')['model']);arrays,certificate=score(model,dataset,scene,'test',relations);result=score_archive(dest/'raw_scores.npz',arrays)
   result.update(method='ILP-SAGE',dataset=dataset,scenario=scene,split='test',model_sha256=choice['model_sha256'],selected_epoch=choice['selected_epoch'],candidate_sha256=certificate['candidate_sha256'],configuration=config,
    candidate_certificate=str((BASE/'inputs'/dataset/scene/'test/certificate.json').relative_to(ROOT)),frozen_selection_sha256=sha(dest/'frozen_selection.json'),TEST_used_for_selection=False,selection='VALID MRR only')
   json_atomic(dest/'metrics.json',result);progress(dict(stage='TEST_complete',scenario=scene,metrics=result['metrics']))
  return
 if smoke:
  model.train();loss=step(positive[:8],0,0);progress(dict(stage='actual_TRAIN_GPU_forward_backward_passed',loss=loss));return
 freeze_json(run_dir/'configuration.json',config);latest=run_dir/'latest_state.pt';best={s:dict(score=-1.,epoch=0) for s in ('inductive','transductive')};start_epoch=1;pending_valid=False
 if latest.exists():
  saved=torch.load(latest,map_location='cpu');assert saved['configuration']==config;model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);restore_rng(saved['rng']);best=saved['best'];pending_valid=saved.get('needs_VALID',False);start_epoch=saved['epoch']+(0 if pending_valid else 1)
 for epoch in range(start_epoch,config['epochs']+1):
  if not pending_valid:
   model.train();losses=[];started=time.time()
   for i,start in enumerate(range(0,len(positive),config['batch_size'])):
    losses.append(step(positive[start:start+config['batch_size']],epoch,i))
   progress(dict(stage='training_epoch_complete',epoch=epoch,loss=float(np.mean(losses)),seconds=time.time()-started))
   torch_atomic(latest,dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=rng_state(),epoch=epoch,best=best,configuration=config,needs_VALID=True))
  for scene in best:
   arrays,certificate=score(model,dataset,scene,'valid',relations);metric=score_archive(run_dir/('latest_valid_'+scene+'.npz'),arrays);value=metric['metrics']['MRR']
   if value>best[scene]['score']:
    best[scene]=dict(score=value,epoch=epoch);torch_atomic(run_dir/('selected_'+scene+'.pt'),dict(model=model.state_dict(),configuration=config,epoch=epoch,validation_metrics=metric,validation_candidate_sha256=certificate['candidate_sha256']))
   progress(dict(stage='VALID',epoch=epoch,scenario=scene,metrics=metric['metrics'],best=best[scene]))
  torch_atomic(latest,dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=rng_state(),epoch=epoch,best=best,configuration=config,needs_VALID=False));pending_valid=False
 for scene in best:
  dest=RESULT/'ILP-SAGE'/dataset/scene;dest.mkdir(parents=True,exist_ok=True);chosen=run_dir/('selected_'+scene+'.pt');selected=torch.load(chosen,map_location='cpu')
  freeze=dict(method='ILP-SAGE',dataset=dataset,scenario=scene,selected_epoch=selected['epoch'],validation_metrics=selected['validation_metrics'],validation_candidate_sha256=selected['validation_candidate_sha256'],model_sha256=sha(chosen),model_file=str(chosen.relative_to(ROOT)),configuration=config,TEST_used_for_selection=False)
  freeze_json(dest/'frozen_selection.json',freeze)
  if (dest/'metrics.json').exists():assert json.loads((dest/'metrics.json').read_text())['model_sha256']==sha(chosen);continue
