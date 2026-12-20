"""Runtime-only optimizations for CoMPILE and SNRI; scientific inputs stay unchanged."""

from collections import OrderedDict
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time
import types

import numpy as np
import torch
from torch.nn import functional as F

from common_protocol import BASE, ROOT, candidate_input, json_atomic, load_training, seed_all, sha, training_negatives


def snri_paths(model, graph, rel_labels, relation_embeddings):
    in_relations = graph.ndata['in_nei_rels']
    head = in_relations[graph.ndata['id'] == 1]
    tail = in_relations[graph.ndata['id'] == 2]
    n_batch, n_head = head.shape
    n_tail = tail.shape[1]
    shape = (n_batch, n_head, n_tail)
    paths = torch.stack((head.unsqueeze(2).expand(shape), rel_labels.reshape(-1, 1, 1).expand(shape),
                         tail.unsqueeze(1).expand(shape)), dim=-1).reshape(-1, 3)
    embedded = F.embedding(paths, relation_embeddings, padding_idx=-1)
    _, last = model.rnn(embedded)
    last = last.reshape(n_batch, n_head * n_tail, model.params.emb_dim)
    if model.params.path_agg == 'mean':
        return last.mean(dim=1)
    assert model.params.path_agg == 'att'
    target = F.embedding(rel_labels, relation_embeddings, padding_idx=-1).unsqueeze(2)
    attention = F.softmax(torch.matmul(last, target).squeeze(2), dim=1).unsqueeze(1)
    return torch.matmul(attention, last).squeeze(1)
