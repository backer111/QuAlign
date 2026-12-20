"""Required runtime helpers extracted verbatim from the frozen source; see evidence manifest."""
import os
from controlled.train import params_for

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

def reference_params(dataset, name, recipe):
    epochs = 50 if recipe == 'paper3' else 40
    p = params_for(dataset, name, epochs)
    p.batch_size = 16 if recipe == 'paper3' else 64
    if recipe == 'paper3':
        p.hop = 3
        p.lr = .01
        p.dropout = 0.
        p.db_path = 'data/%s/controlled_reference_v1_en_True_neg_1_hop_3' % dataset
    p.clip = 1000
    p.num_bases = 4
    p.rel_emb_dim = 32
    p.attn_rel_emb_dim = 32
    p.emb_dim = 32
    p.num_gcn_layers = 3
    p.gnn_agg_type = 'sum'
    p.add_ht_emb = True
    p.has_attn = True
    p.early_stop = 0 if recipe == 'paper3' else 5
    return p
