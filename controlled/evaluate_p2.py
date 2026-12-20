"""Required runtime helpers extracted verbatim from the frozen source; see evidence manifest."""
from pathlib import Path
import numpy as np
import scipy.sparse as ssp
from controlled.protocol_p2 import read_triples
from roughsets.evaluate_inductive import incidence_matrix
from utils.graph_utils import ssp_multigraph_to_dgl

def graph_context(folder,entities,mapping):
    ei={x:i for i,x in enumerate(entities)};rows=read_triples(Path(folder)/'train.txt');by_rel={i:[] for i in mapping.values()}
    for h,r,t in rows:
        if r not in mapping:raise ValueError('Unseen context relation '+r)
        by_rel[mapping[r]].append((ei[h],ei[t]))
    adj=[]
    for i in range(len(mapping)):
        pairs=by_rel[i];src=[p[0] for p in pairs];dst=[p[1] for p in pairs]
        adj.append(ssp.csc_matrix((np.ones(len(pairs),dtype=np.uint8),(src,dst)),shape=(len(ei),len(ei))))
    incidence=incidence_matrix(adj);incidence=incidence+incidence.T
    return adj,ssp_multigraph_to_dgl(adj),incidence
