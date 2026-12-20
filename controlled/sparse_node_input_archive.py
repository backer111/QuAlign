"""Lossless CSR storage of complete features; original canonical keys preserved.

Only storage changes. Dense float32 features are reconstructed exactly before
the unchanged model consumes them, and every reconstructed key is checked.
"""
from pathlib import Path
import fcntl,json,zipfile
import numpy as np
import torch,dgl
from controlled.canonical_inputs import canonical_graph
from controlled.numeric_input_loader import sha256
from controlled.streaming_canonical_inputs import graph_arrays

ARRAYS=('node_offsets','edge_offsets','feature_offsets','feature_columns','feature_values',
        'feature_dimension','anchor','source','target','edge_type','edge_label','relations','inverse')


class SparseNodeStreamWriter:
    def __init__(self,path):
        self.path=Path(path)
        if self.path.exists(): raise ValueError('Completed archive exists')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.spool=self.path.with_name(self.path.stem+'.sparse-building');self.spool.mkdir(exist_ok=False)
        self.handles={};self.specifications={}
        self.node_offsets=[0];self.edge_offsets=[0];self.nonzeros=0
        self.keys=[];self.relations=[];self.inverse=[];self.lookup={};self.feature_dimension=None

    def write(self,name,value):
        value=np.ascontiguousarray(value);spec=(value.dtype.str,value.shape[1:])
        if name not in self.handles:
            self.handles[name]=(self.spool/(name+'.raw')).open('xb');self.specifications[name]=spec
        if self.specifications[name]!=spec: raise ValueError('Feature archive schema changed')
        value.tofile(self.handles[name])

    def add(self,graph,relation):
        key,clean=canonical_graph(graph,int(relation))
        if key not in self.lookup:
            values=graph_arrays(clean);features=values.pop('feat')
            if features.dtype!=np.float32 or features.ndim!=2 or not np.isfinite(features).all(): raise ValueError('Expected finite raw float32 input features')
            dim=features.shape[1]
            if dim>=np.iinfo(np.int16).max: raise ValueError('Feature width requires a wider explicit archive schema')
            if self.feature_dimension is None:
                self.feature_dimension=dim;self.write('feature_offsets',np.array([0],dtype=np.int64))
            if dim!=self.feature_dimension: raise ValueError('Inconsistent feature width')
            row,col=np.nonzero(features.view(np.uint32))
            end=self.nonzeros+np.cumsum(np.bincount(row,minlength=len(features)),dtype=np.int64)
            self.write('feature_offsets',end)
            self.write('feature_columns',col.astype(np.int16))
            self.write('feature_values',features[row,col])
            self.nonzeros+=len(row)
            for name,value in values.items(): self.write(name,value)
            self.lookup[key]=len(self.keys);self.keys.append(key);self.relations.append(int(relation))
            self.node_offsets.append(self.node_offsets[-1]+clean.number_of_nodes())
            self.edge_offsets.append(self.edge_offsets[-1]+clean.number_of_edges())
        self.inverse.append(self.lookup[key]);return key

    def finish(self):
        if not self.keys: raise ValueError('Empty feature archive')
        for handle in self.handles.values(): handle.close()
        node_total=self.node_offsets[-1];edge_total=self.edge_offsets[-1]
        counts={'feature_offsets':node_total+1,'feature_columns':self.nonzeros,'feature_values':self.nonzeros,'anchor':node_total}
        values={}
        for name,(dtype,trailing) in self.specifications.items():
            count=counts.get(name,edge_total);shape=(count,)+trailing
            values[name]=np.memmap(self.spool/(name+'.raw'),dtype=dtype,mode='r',shape=shape) if count else np.empty(shape,dtype=dtype)
        values.update(node_offsets=np.asarray(self.node_offsets,dtype=np.int64),edge_offsets=np.asarray(self.edge_offsets,dtype=np.int64),
            feature_dimension=np.asarray([self.feature_dimension],dtype=np.int64),relations=np.asarray(self.relations,dtype=np.int64),inverse=np.asarray(self.inverse,dtype=np.int64))
        tmp=self.path.with_name(self.path.stem+'.sparse-building.npz');np.savez_compressed(tmp,**values);tmp.replace(self.path)
        for value in values.values():
            if isinstance(value,np.memmap): value._mmap.close()
        for name in self.specifications: (self.spool/(name+'.raw')).unlink()
        self.spool.rmdir();return self.path

    def close(self):
        for handle in self.handles.values():
            if not handle.closed: handle.close()


def mapped_sparse_arrays(path,unpacked_root='controlled/sparse_node_inputs_unpacked_v1'):
    digest=sha256(path);folder=Path(unpacked_root)/digest;folder.mkdir(parents=True,exist_ok=True)
    with (folder/'unpack.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);manifest=folder/'complete.json'
        if not manifest.exists():
            hashes={}
            with zipfile.ZipFile(path) as archive:
                if set(archive.namelist())!={n+'.npy' for n in ARRAYS}: raise ValueError('Unexpected sparse archive members')
                for name in ARRAYS:
                    dest=folder/(name+'.npy');tmp=dest.with_suffix('.npy.building')
                    with archive.open(name+'.npy') as source,tmp.open('wb') as output:
                        while True:
                            block=source.read(1024*1024)
                            if not block: break
                            output.write(block)
                    hashes[name]=sha256(tmp);tmp.replace(dest)
            tmp=manifest.with_suffix('.json.building');tmp.write_text(json.dumps({'archive_sha256':digest,'array_sha256':hashes},indent=2));tmp.replace(manifest)
        saved=json.loads(manifest.read_text())
        if saved['archive_sha256']!=digest: raise ValueError('Archive identity changed')
    for name in ARRAYS:
        if sha256(folder/(name+'.npy'))!=saved['array_sha256'][name]: raise ValueError('Unpacked sparse feature arrays changed')
    return {name:np.load(folder/(name+'.npy'),mmap_mode='r',allow_pickle=False) for name in ARRAYS}


class SparseLazyGraphs:
    def __init__(self,arrays,keys): self.arrays=arrays;self.keys=keys
    def __len__(self): return len(self.keys)
    def __getitem__(self,index):
        if isinstance(index,slice): return [self[i] for i in range(*index.indices(len(self)))]
        if index<0: index+=len(self)
        if not 0<=index<len(self): raise IndexError(index)
        a=self.arrays;ns,ne=map(int,a['node_offsets'][index:index+2]);es,ee=map(int,a['edge_offsets'][index:index+2]);dim=int(a['feature_dimension'][0])
        graph=dgl.DGLGraph();graph.add_nodes(ne-ns)
        if ee>es: graph.add_edges(a['source'][es:ee].copy(),a['target'][es:ee].copy())
        pointers=a['feature_offsets'][ns:ne+1];start,end=map(int,(pointers[0],pointers[-1]))
        features=np.zeros((ne-ns,dim),dtype=np.float32)
        rows=np.repeat(np.arange(ne-ns),np.diff(pointers))
        features[rows,a['feature_columns'][start:end]]=a['feature_values'][start:end]
        graph.ndata['feat']=torch.from_numpy(features);graph.ndata['id']=torch.from_numpy(a['anchor'][ns:ne].copy())
        graph.edata['type']=torch.from_numpy(a['edge_type'][es:ee].copy()).long();graph.edata['label']=torch.from_numpy(a['edge_label'][es:ee].copy()).long()
        key,clean=canonical_graph(graph,int(a['relations'][index]))
        if key!=self.keys[index]: raise ValueError('Sparse feature round trip changed a canonical input')
        return clean


class SparseLazyCanonicalInputs:
    def __init__(self,path,keys,unpacked_root='controlled/sparse_node_inputs_unpacked_v1'):
        self.arrays=mapped_sparse_arrays(path,unpacked_root);a=self.arrays
        self.keys=list(keys);self.relations=a['relations'].copy();self.inverse=a['inverse'].copy()
        if len(self.relations)!=len(self.keys): raise ValueError('Relation/key count differs')
        for name,total in [('node_offsets',len(a['anchor'])),('edge_offsets',len(a['source']))]:
            v=a[name]
            if len(v)!=len(self.keys)+1 or v[0]!=0 or v[-1]!=total or (np.diff(v)<0).any(): raise ValueError('Invalid graph offsets')
        ptr=a['feature_offsets']
        if len(ptr)!=len(a['anchor'])+1 or ptr[0]!=0 or ptr[-1]!=len(a['feature_values']) or len(a['feature_values'])!=len(a['feature_columns']) or (np.diff(ptr)<0).any(): raise ValueError('Invalid CSR feature offsets')
        if len(a['feature_columns']) and (a['feature_columns'].min()<0 or a['feature_columns'].max()>=a['feature_dimension'][0]): raise ValueError('Feature column outside schema')
        if self.inverse.ndim!=1 or not len(self.inverse) or self.inverse.min()<0 or self.inverse.max()>=len(self.keys): raise ValueError('Invalid inverse mapping')
        self.graphs=SparseLazyGraphs(a,self.keys)


def load_sparse_inputs_lazy(path,keys,unpacked_root='controlled/sparse_node_inputs_unpacked_v1'):
    return SparseLazyCanonicalInputs(path,keys,unpacked_root)
