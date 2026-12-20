"""Required runtime helpers extracted verbatim from the frozen source; see evidence manifest."""
import random
import torch
import numpy as np
import scipy.sparse as ssp

def incidence_matrix(adj_list):
    """
    计算关联矩阵
    
    参数:
        adj_list: 邻接矩阵列表
    """
    rows, cols, dats = [], [], []
    dim = adj_list[0].shape
    for adj in adj_list:
        adjcoo = adj.tocoo()
        rows += adjcoo.row.tolist()
        cols += adjcoo.col.tolist()
        dats += adjcoo.data.tolist()
    row = np.array(rows)
    col = np.array(cols)
    data = np.array(dats)
    return ssp.csc_matrix((data, (row, col)), shape=dim)

def _bfs_relational(adj, roots, max_nodes_per_hop=None):
    """
    多边类型图的BFS。返回层级集列表。
    """
    visited = set()
    current_lvl = set(roots)
    
    next_lvl = set()
    
    while current_lvl:
        for v in current_lvl:
            visited.add(v)
        
        next_lvl = _get_neighbors(adj, current_lvl)
        next_lvl -= visited  # 集合差
        
        if max_nodes_per_hop and max_nodes_per_hop < len(next_lvl):
            next_lvl = set(random.sample(next_lvl, max_nodes_per_hop))
        
        yield next_lvl
        
        current_lvl = set.union(next_lvl)

def _get_neighbors(adj, nodes):
    """
    获取节点集合在图中的邻居集合
    """
    sp_nodes = _sp_row_vec_from_idx_list(list(nodes), adj.shape[1])
    sp_neighbors = sp_nodes.dot(adj)
    neighbors = set(ssp.find(sp_neighbors)[1])  # 转换为索引集合
    return neighbors

def _sp_row_vec_from_idx_list(idx_list, dim):
    """
    从索引列表创建稀疏向量
    """
    shape = (1, dim)
    data = np.ones(len(idx_list))
    row_ind = np.zeros(len(idx_list))
    col_ind = list(idx_list)
    return ssp.csr_matrix((data, (row_ind, col_ind)), shape=shape)

def get_neighbor_nodes(roots, adj, h=1, max_nodes_per_hop=None):
    """
    获取节点的邻居节点
    """
    bfs_generator = _bfs_relational(adj, roots, max_nodes_per_hop)
    lvls = list()
    for _ in range(h):
        try:
            lvls.append(next(bfs_generator))
        except StopIteration:
            pass
    return set().union(*lvls) if lvls else set()

def remove_nodes(A_incidence, nodes):
    """
    从关联矩阵中移除节点
    """
    idxs_wo_nodes = list(set(range(A_incidence.shape[1])) - set(nodes))
    return A_incidence[idxs_wo_nodes, :][:, idxs_wo_nodes]

def node_label_new(subgraph, max_distance=1):
    """
    双半径节点标记(DRNL)的实现
    """
    roots = [0, 1]
    sgs_single_root = [remove_nodes(subgraph, [root]) for root in roots]
    dist_to_roots = [np.clip(ssp.csgraph.dijkstra(sg, indices=[0], directed=False, unweighted=True, limit=1e6)[:, 1:], 0, 1e7) for r, sg in enumerate(sgs_single_root)]
    dist_to_roots = np.array(list(zip(dist_to_roots[0][0], dist_to_roots[1][0])), dtype=int)
    
    target_node_labels = np.array([[0, 1], [1, 0]])
    labels = np.concatenate((target_node_labels, dist_to_roots)) if dist_to_roots.size else target_node_labels
    
    enclosing_subgraph_nodes = np.where(np.max(labels, axis=1) <= max_distance)[0]
    return labels, enclosing_subgraph_nodes

def prepare_features(subgraph, n_labels, max_n_label, n_feats=None):
    """
    准备节点特征
    """
    # 对节点标签特征进行one-hot编码，并与n_feats连接
    n_nodes = subgraph.number_of_nodes()
    label_feats = np.zeros((n_nodes, max_n_label[0] + 1 + max_n_label[1] + 1))
    label_feats[np.arange(n_nodes), n_labels[:, 0]] = 1
    label_feats[np.arange(n_nodes), max_n_label[0] + 1 + n_labels[:, 1]] = 1
    n_feats = np.concatenate((label_feats, n_feats), axis=1) if n_feats is not None else label_feats
    subgraph.ndata['feat'] = torch.FloatTensor(n_feats)
    
    head_id = np.argwhere([label[0] == 0 and label[1] == 1 for label in n_labels])
    tail_id = np.argwhere([label[0] == 1 and label[1] == 0 for label in n_labels])
    n_ids = np.zeros(n_nodes)
    n_ids[head_id] = 1  # head
    n_ids[tail_id] = 2  # tail
    subgraph.ndata['id'] = torch.FloatTensor(n_ids)
    
    return subgraph
