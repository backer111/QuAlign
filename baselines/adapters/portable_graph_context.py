"""QRT2-hop extractor using explicit DGL NID/EID across CUDA-capable DGL versions."""
from collections import OrderedDict
from pathlib import Path
import hashlib,json,pickle,struct
import numpy as np
import torch,dgl,lmdb,networkx as nx,scipy.sparse as sp
from common_protocol import ROOT,BASE,sha
from controlled.protocol import read_triples
from roughsets.evaluate_inductive import incidence_matrix,get_neighbor_nodes,node_label_new,prepare_features

class PortableContext:
 def __init__(self,dataset,entities,relations,neighbor_relations=False,cache_name='train'):
  self.dataset=dataset;self.entities=entities;self.relations=relations;self.neighbor_relations=neighbor_relations
  ei={e:i for i,e in enumerate(entities)};ri={r:i for i,r in enumerate(relations)}
  rows=read_triples(ROOT/'data'/dataset/'train.txt');self.rows=rows
  encoded=np.array([[ei[h],ei[t],ri[r]] for h,r,t in rows],np.int32);n=len(entities)
  self.adj=[];network=nx.MultiDiGraph();network.add_nodes_from(range(n))
  for r in range(len(relations)):
   pairs=encoded[encoded[:,2]==r];adj=sp.csc_matrix((np.ones(len(pairs),np.uint8),(pairs[:,0],pairs[:,1])),shape=(n,n));self.adj.append(adj)
   coo=adj.tocoo();network.add_edges_from((int(s),int(t),dict(type=r)) for s,t in zip(coo.row,coo.col))
  self.support=dgl.from_networkx(network,edge_attrs=['type'])
  self.label_base=incidence_matrix(self.adj);self.incidence=self.label_base+self.label_base.T;self.neighbors={}
  self.memory=OrderedDict();self.max_memory=1024
  identity=hashlib.sha256(json.dumps([dataset,entities,relations,cache_name,'portable-DRNL2-v1']).encode()).hexdigest()
  folder=BASE/'inputs/portable_graph_cache'/identity;folder.mkdir(parents=True,exist_ok=True)
  self.store=lmdb.open(str(folder),map_size=8*1024**3,max_readers=64,readahead=False)
  if neighbor_relations:
   # Preserve the official degree/multiplicity-based75th-percentile bags. Both
   # matrices are derived solely from support TRAIN triples, never held-out edges.
   rng=np.random.RandomState(2026);bags=[{},{}]
   for h,t,r in encoded:
    bags[0].setdefault(int(h),[]).append(int(r));bags[1].setdefault(int(t),[]).append(int(r))
   matrices=[]
   for bag in bags:
    width=max(1,int(np.percentile([len(v) for v in bag.values()],75)))
    matrix=np.full((n,width),len(relations),np.int64)
    for entity,values in bag.items():
     arr=np.asarray(values,np.int64)
     if len(arr)>width:arr=arr[rng.choice(np.arange(len(arr)),width)]
     matrix[entity,:len(arr)]=arr
    matrices.append(matrix)
   self.out_rels,self.in_rels=matrices
 def neighborhood(self,node):
  if node not in self.neighbors:self.neighbors[node]=frozenset(get_neighbor_nodes({node},self.incidence,2))
  return self.neighbors[node]
 def graph(self,row,need_identity=False):
  h,t,r=map(int,row);key=struct.pack('<iii',h,t,r);cached=self.memory.get(key)
  if cached is None:
   with self.store.begin() as tx:blob=tx.get(key)
   if blob is None:
    nodes=[h,t]+sorted((self.neighborhood(h)&self.neighborhood(t))-{h,t})
    labels,keep=node_label_new(self.label_base[nodes,:][:,nodes],max_distance=2);nodes=np.asarray(nodes,np.int64)[keep];labels=np.minimum(labels[keep],[2,2])
    g=dgl.node_subgraph(self.support,torch.from_numpy(nodes))
    assert np.array_equal(g.ndata[dgl.NID].numpy(),nodes)
    edge_type=self.support.edata['type'][g.edata[dgl.EID]];src,dst=g.edges();src=src.numpy().astype(np.int32);dst=dst.numpy().astype(np.int32);rel=edge_type.numpy().astype(np.int32)
    if not np.any((src==0)&(dst==1)&(rel==r)):src=np.r_[src,0].astype(np.int32);dst=np.r_[dst,1].astype(np.int32);rel=np.r_[rel,r].astype(np.int32)
    payload=(src,dst,rel,labels.astype(np.int32),nodes);blob=pickle.dumps(payload,protocol=4)
    with self.store.begin(write=True) as tx:tx.put(key,blob,overwrite=False)
   src,dst,rel,labels,nodes=pickle.loads(blob)
   g=dgl.graph((src.astype(np.int64),dst.astype(np.int64)),num_nodes=len(nodes));g.edata['type']=torch.from_numpy(rel.astype(np.int64));g.edata['label']=torch.full((len(rel),),r,dtype=torch.long)
   prepare_features(g,labels,np.array([2,2]));g.ndata['r_label']=torch.full((len(nodes),),r,dtype=torch.long)
   semantic=[]
   if self.neighbor_relations:
    g.ndata['out_nei_rels']=torch.from_numpy(self.out_rels[nodes].copy());g.ndata['in_nei_rels']=torch.from_numpy(self.in_rels[nodes].copy());semantic=[self.out_rels[nodes],self.in_rels[nodes]]
   identity=hashlib.sha256(pickle.dumps((src,dst,rel,labels,r,semantic),protocol=4)).hexdigest();cached=(g,identity);self.memory[key]=cached
   if len(self.memory)>self.max_memory:self.memory.popitem(last=False)
  else:self.memory.move_to_end(key)
  return cached if need_identity else cached[0]
 def close(self):self.memory.clear();self.store.sync();self.store.close()
