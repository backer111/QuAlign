"""Required runtime helpers extracted verbatim from the frozen source; see evidence manifest."""
import os
import argparse, ast, json, random, time, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from subgraph_extraction.datasets import SubgraphDataset, generate_subgraph_datasets
from utils.graph_utils import collate_dgl, move_batch_to_device_dgl

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')

class FrozenGraphs(Dataset):
    def __init__(self,source,max_bytes=2*1024**3):
        self.source=source;self.rows=[];estimate=0;started=time.time()
        for i in range(len(source)):
            row=source[i]
            for graph in [row[0]]+row[3]:
                estimate+=4096+graph.number_of_edges()*48+graph.number_of_nodes()*(48+graph.ndata['feat'].shape[1]*4)
            if estimate>max_bytes:
                self.rows=None;break
            self.rows.append(row)
        self.estimated_bytes=estimate;self.cached=self.rows is not None
        print(json.dumps({'graph_cache':self.cached,'samples':len(source),'estimated_bytes':estimate,'seconds':time.time()-started}),flush=True)
    def __len__(self):return len(self.source)
    @staticmethod
    def copy_graph(graph):
        # DGL 0.4 may share tensors for a single-graph batch. Keep cache immutable.
        copied=graph.local_var()
        for key in graph.ndata:copied.ndata[key]=graph.ndata[key].clone()
        for key in graph.edata:copied.edata[key]=graph.edata[key].clone()
        return copied
    def __getitem__(self,i):
        if not self.cached:return self.source[i]
        row=self.rows[i]
        return (self.copy_graph(row[0]),row[1],row[2],[self.copy_graph(g) for g in row[3]],row[4],row[5])

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def params_for(dataset,name,epochs):
    tree=ast.parse(Path('roughsets/phase2_joint_training.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='parse_args')
    ns={'argparse':argparse};exec(compile(ast.Module(body=[fn],type_ignores=[]),'defaults','exec'),ns)
    old=sys.argv;sys.argv=['controlled'];p=ns['parse_args']();sys.argv=old
    p.dataset=dataset;p.experiment_name=name;p.num_epochs=epochs;p.device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    p.main_dir='.';p.exp_dir='runs/'+name;p.file_paths={s:'data/%s/%s.txt'%(dataset,s) for s in ['train','valid']}
    p.hop=2;p.enclosing_sub_graph=True;p.num_neg_samples_per_link=1;p.num_workers=2
    p.use_kge_embeddings=False;p.add_traspose_rels=False;p.enable_rough_features=False
    p.lr=.001;p.batch_size=16;p.dropout=.1;p.edge_dropout=.5;p.num_gcn_layers=3;p.emb_dim=32
    p.eval_every=3;p.early_stop=5;p.margin=10;p.l2=.0005
    p.collate_fn=collate_dgl;p.move_batch_to_device=move_batch_to_device_dgl
    p.db_path='data/%s/controlled_v1_en_True_neg_1_hop_2'%dataset
    return p

def prepare_data(p):
    maps=Path('roughsets/output')/(p.dataset+'_relation2id.json');mapping=json.loads(maps.read_text())
    cache=Path(p.db_path)
    if not cache.exists():
        seed_all(1729);generate_subgraph_datasets(p,saved_relation2id=mapping,max_label_value=getattr(p,'cache_label_limit',None))
    (Path('data')/p.dataset/'relation2id.json').write_text(json.dumps(mapping))
    common=dict(included_relations=mapping,add_traspose_rels=False,num_neg_samples_per_link=p.num_neg_samples_per_link,use_kge_embeddings=False,dataset=p.dataset)
    train=SubgraphDataset(p.db_path,'train_pos','train_neg',p.file_paths,file_name='train',**common)
    valid=SubgraphDataset(p.db_path,'valid_pos','valid_neg',p.file_paths,file_name='valid',**common)
    p.num_rels=train.num_rels;p.aug_num_rels=train.aug_num_rels;p.inp_dim=train.n_feat_dim;p.max_label_value=train.max_n_label
    return train,valid,mapping
