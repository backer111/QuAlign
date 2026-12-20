"""Bound edge-message allocations for the final large FB runs."""
import torch, numpy as np, types
from pathlib import Path
from torch.nn import functional as F

import dgl, inspect, textwrap, functools
from torch.utils.checkpoint import checkpoint
import dgl.function as fn
def chunks(x,w,t):
    def part(x,w,t):
        return torch.bmm(x.unsqueeze(1),w.index_select(0,t)).squeeze(1)
    if len(x)<=16384: return part(x,w,t)
    outputs=[]
    for i in range(0,len(x),16384):
        args=x[i:i+16384],w,t[i:i+16384]
        if torch.is_grad_enabled():
            v=checkpoint(part,*args,preserve_rng_state=False,use_reentrant=False)
        else: v=part(*args)
        outputs.append(v)
    return torch.cat(outputs)
def patch(model):
    layers=[l for l in model.modules() if type(l).__name__=='RGCNBasisLayer']
    assert layers
    for layer in layers:
        assert layer.aggregator.__class__.__name__=='SumAggregator',type(layer.aggregator)
    for cls in {type(l) for l in layers}:
        old=cls.propagate
        if getattr(old,'compact',False):continue
        src=textwrap.dedent(inspect.getsource(old))
        def replace(a,b):
            nonlocal src
            assert src.count(a)==1,a
            src=src.replace(a,b)
        var='edge_data' if 'edge_data.unsqueeze' in src else 'edges.src[input_]'
        replace("w = weight.index_select(0, edges.data['type'])","")
        replace('torch.bmm('+var+'.unsqueeze(1), w).squeeze(1)',"chunks("+var+",weight,edges.data['type'])")
        replace('device=w.device','device=weight.device')
        replace('curr_emb = torch.mm(edges.dst[input_], self.self_loop_weight)','')
        replace("return {'curr_emb': curr_emb, 'msg': msg, 'alpha': a}","return {'_weighted': msg*a}")
        replace('g.update_all(msg_func, self.aggregator, None)',"""node_input = g.ndata[input_]
    loop = torch.mm(node_input, self.self_loop_weight)
    g.update_all(msg_func, fn.sum('_weighted','_neigh'))
    total = g.ndata.pop('_neigh') + loop
    g.ndata['h'] = total.masked_fill((g.in_degrees()==0).view(-1,1),0)""")
        ns=dict(old.__globals__,fn=fn,chunks=chunks)
        exec(compile(src,str(Path(__file__).resolve()),'exec'),ns)
        cls.propagate=ns['propagate']
        cls.propagate.compact=True
def fast_paths(graph,r,limit):
    assert limit==2
    src,dst=graph.edges()
    src=src.numpy();dst=dst.numpy();kinds=graph.edata['type'].numpy()
    direct={};backs={}
    for i in np.flatnonzero(src==0):direct.setdefault(int(dst[i]),[]).append(int(kinds[i]))
    for i in np.flatnonzero(dst==1):backs.setdefault(int(src[i]),[]).append(int(kinds[i]))
    paths=[(v,) for v in direct.get(1,()) if v!=r]
    for u,first in direct.items():
        if u not in (0,1):paths.extend((a,b) for a in first for b in backs.get(u,()))
    return tuple(paths)

def conv(layer,x,adj,out_norm,in_norm):
    assert layer._norm=='both' and layer._in_feats==layer._out_feats and layer._activation is None
    z=adj.T @ (x*out_norm)
    z=(z @ layer.weight)*in_norm
    if layer.bias is not None:z=z+layer.bias
    return F.relu(z)
def pooled(model,nodes):
    # The published branch detaches learned features and uses unweighted edges plus one self-loop.
    with torch.no_grad():
        h,scores=model.gsl(nodes)
        adj=(scores.detach()!=0).to(dtype=h.dtype)
        adj.diagonal().add_(1)
        a=adj.sum(1).pow(-0.5)[:,None]
        b=adj.sum(0).pow(-0.5)[:,None]
    y=conv(model.g_learn.conv1,h.detach(),adj,a,b)
    z=conv(model.g_learn.conv2,y,adj,a,b)
    skip=y.mean(0)
    last=z.mean(0)
    return skip+last+last
def raw(self,features):
    model=self.model
    dev=next(model.parameters()).device
    assert dev.type=='cuda'
    g=dgl.batch(features).to(dev)
    rels=torch.stack([x.edata['label'][0] for x in features]).to(dev)
    g.ndata['h'],_=model.gnn(g)
    out=dgl.mean_nodes(g,'repr')
    pieces=[out.flatten(1)]
    if model.params.add_ht_emb:
        pieces.extend([g.ndata['repr'][g.ndata['id']==r].flatten(1) for r in (1,2)])
    learned=torch.stack([pooled(model,v) for v in g.ndata['h'].split(g.batch_num_nodes().tolist())])
    pieces.extend([model.rel_emb(rels),learned])
    return model.fc_layer(torch.cat(pieces,dim=1)).reshape(-1)

def predict_s2(self,features,training):
    if training:return raw(self,features)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(self.eval_seed)
        return raw(self,features)

def install(recipe):
    patch(recipe.model)
    if recipe.method=='S2DN':
        recipe.raw=types.MethodType(raw,recipe)
        recipe.predict=types.MethodType(predict_s2,recipe)
    if recipe.method=='LogCo-Lmax2-hop3':
        import logco_adapter
        logco_adapter.directed_paths=fast_paths
