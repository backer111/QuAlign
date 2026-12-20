"""Lossless fixed64 CSR batch assembly; identical v1 FP64 stacked model math."""
import time
import numpy as np
import torch
import dgl
from controlled.train import FrozenGraphs
from controlled.stacked_checkpoint_scoring_core import StackedCheckpoints


class ArrayBatch:
    def __init__(self, arrays, start, stop):
        a=arrays
        nodes=np.asarray(a['node_offsets'][start:stop+1])
        edges=np.asarray(a['edge_offsets'][start:stop+1])
        ns,ne=int(nodes[0]),int(nodes[-1]);es,ee=int(edges[0]),int(edges[-1])
        self.batch_num_nodes=np.diff(nodes).tolist()
        self.n=ne-ns;self.e=ee-es
        pointer=np.asarray(a['feature_offsets'][ns:ne+1]);fs,fe=int(pointer[0]),int(pointer[-1])
        features=np.zeros((self.n,int(a['feature_dimension'][0])),dtype=np.float32)
        row=np.repeat(np.arange(self.n),np.diff(pointer))
        features[row,a['feature_columns'][fs:fe]]=a['feature_values'][fs:fe]
        offsets=np.repeat(nodes[:-1]-ns,np.diff(edges))
        src=np.asarray(a['source'][es:ee])+offsets
        dst=np.asarray(a['target'][es:ee])+offsets
        self.source=torch.from_numpy(src.astype(np.int64,copy=False))
        self.target=torch.from_numpy(dst.astype(np.int64,copy=False))
        self.degree=torch.from_numpy(np.bincount(dst,minlength=self.n).astype(np.int64,copy=False))
        self.ndata={'feat':torch.from_numpy(features),'id':torch.from_numpy(a['anchor'][ns:ne].copy())}
        self.edata={'type':torch.from_numpy(a['edge_type'][es:ee].copy()).long(),'label':torch.from_numpy(a['edge_label'][es:ee].copy()).long()}
    def all_edges(self,order='eid'):
        if order!='eid':raise ValueError('Only stored canonical edge order allowed')
        return self.source,self.target
    def in_degrees(self):return self.degree
    def number_of_nodes(self):return self.n
    def number_of_edges(self):return self.e


def score_checkpoints(inputs,template,checkpoints,device='cuda:0',unique=None,start_index=0,on_batch=None):
    started=time.time();scorer=StackedCheckpoints(template,checkpoints,device)
    if unique is None:unique=np.empty((len(checkpoints),len(inputs.graphs)),dtype=np.float64)
    if unique.shape!=(len(checkpoints),len(inputs.graphs)) or (start_index%64 and start_index!=len(inputs.graphs)):raise ValueError('Wrong fixed64 scoring layout')
    prepare_seconds=forward_seconds=0.
    with torch.no_grad():
        for start in range(start_index,len(inputs.graphs),64):
            stop=min(start+64,len(inputs.graphs));tic=time.time()
            if hasattr(inputs,'arrays'):
                graph=ArrayBatch(inputs.arrays,start,stop)
            else:
                graph=dgl.batch([FrozenGraphs.copy_graph(g) for g in inputs.graphs[start:stop]])
            relations=torch.as_tensor(np.asarray(inputs.relations[start:stop]),device=scorer.device,dtype=torch.long)
            prepare_seconds+=time.time()-tic;tic=time.time()
            values=scorer(graph,relations).cpu().numpy()
            if values.shape!=(len(checkpoints),stop-start) or not np.isfinite(values).all():raise ValueError('Malformed stacked score array')
            unique[:,start:stop]=values;forward_seconds+=time.time()-tic
            if on_batch is not None:on_batch(stop,unique)
    return unique[:,inputs.inverse],{'device':str(scorer.device),'checkpoints':len(checkpoints),'candidate_rows':len(inputs.inverse),'unique_inputs':len(inputs.graphs),'batch_size':64,'edge_chunk_size':4096,'seconds':time.time()-started,'resumed_at_unique_input':start_index,'prepare_seconds':prepare_seconds,'forward_seconds':forward_seconds,'execution':'stacked_checkpoints_float64_v2_lossless_array_batch','original_layers_used':False}
