"""Unmodified official SNRI model and MI objective, matched-protocol driver."""
from pathlib import Path
import argparse,json,os,sys,time,types
import numpy as np
import torch
from common_protocol import *
import dgl
from portable_graph_context import PortableContext

def GraphContext(dataset,entities,relations,cache_name):return PortableContext(dataset,entities,relations,neighbor_relations=True,cache_name=cache_name)

class OfficialSNRI(torch.nn.Module):
 def __init__(self,relations):
  super().__init__();repo=ROOT/'baselines/upstream/SNRI';import ast,importlib
  package=types.ModuleType('official_snri');package.__path__=[str(repo/'model')];sys.modules['official_snri']=package
  module=importlib.import_module('official_snri.dgl.graph_classifier');assert Path(module.__file__).resolve()==(repo/'model/dgl/graph_classifier.py').resolve()
  defaults={}
  for n in ast.walk(ast.parse((repo/'train.py').read_text())):
   if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument' and n.args:
    name=ast.literal_eval(n.args[0]).lstrip('-').replace('-','_');kw={k.arg:k.value for k in n.keywords}
    if 'default' in kw:
     try:defaults[name]=ast.literal_eval(kw['default'])
     except (ValueError,TypeError):pass
    elif 'action' in kw:
     action=ast.literal_eval(kw['action']);defaults[name]=action=='store_false'
  defaults.update(max_label_value=[2,2],num_rels=len(relations),aug_num_rels=len(relations),inp_dim=6+defaults['sem_dim'],device=torch.device('cuda'))
  self.params=types.SimpleNamespace(**defaults);self.core=module.GraphClassifier(self.params,{r:i for i,r in enumerate(relations)},None).cuda()
  self.margin=torch.nn.MarginRankingLoss(self.params.margin,reduction='sum');self.bce=torch.nn.BCEWithLogitsLoss()
 def batch(self,graphs):
  labels=torch.tensor([int(g.edata['label'][0]) for g in graphs],dtype=torch.long,device='cuda')
  return dgl.batch(graphs).to('cuda'),labels
 def forward(self,graphs):return self.core(self.batch(graphs))
 def training_loss(self,positive,negative):
  p_data=self.batch(positive);n_data=self.batch(negative);corrupted=self.batch(positive)
  p,s_G,s_g=self.core(p_data,is_return_emb=True);n=self.core(n_data)
  loss=self.margin(p.reshape(-1),n.reshape(-1),torch.ones_like(p.reshape(-1)))
  if self.params.coef_dgi_loss:
   _,_,s_cor=self.core(corrupted,is_return_emb=True,cor_graph=True)
   logits=self.core.get_logits(s_G,s_g,s_cor)
   labels=torch.cat([torch.ones(len(positive)),torch.zeros(len(positive))]).cuda()
   loss=loss+self.params.coef_dgi_loss*self.bce(logits,labels)
  return loss

