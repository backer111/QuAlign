"""Complete node-context inputs for fixed VALID or held-out benchmark queries."""
from pathlib import Path
import fcntl
import hashlib
import json
import time
import numpy as np
from controlled.protocol import read_triples
from controlled.protocol_p2 import generate_candidates
from controlled.evaluate_p2 import graph_context
from controlled.node_role_evaluation import extract_graph_with_nodes
from controlled.node_role_encoder import append_node_context
from controlled.role_context import RelationProfiles
from controlled.sparse_node_input_archive import SparseNodeStreamWriter as NumericStreamWriter, load_sparse_inputs_lazy as load_inputs_lazy
from controlled.numeric_input_loader import sha256
from controlled.artifact_io import atomic_json


def isolation_counts(candidate, meta, dataset, split):
    """Count actual split and candidate violations, without inspecting scores."""
    visible = ['train', 'valid'] + (['test'] if split == 'test' else [])
    if meta['visible_splits'] != visible or meta['split'] != split:
        raise ValueError('Candidate visibility does not match this evaluation split')
    files = {s: Path('data') / dataset / (s + '.txt') for s in visible}
    rows = {s: read_triples(path) for s, path in files.items()}
    if {s: sha256(path) for s, path in files.items()} != meta['data_sha256']:
        raise ValueError('Candidate metadata does not match the actual data files')
    e2i = {name: i for i, name in enumerate(meta['entities'])}
    r2i = {name: i for i, name in enumerate(meta['relations'])}
    encoded = {s: {(e2i[h], e2i[t], r2i[r]) for h, r, t in triples}
               for s, triples in rows.items()}
    known = set().union(*encoded.values())
    with np.load(candidate, allow_pickle=False) as data:
        links = data['triples'].copy()
    if links.ndim != 3 or links.shape[2] != 3 or len(links) != len(meta['source_indices']):
        raise ValueError('Malformed evaluation candidates')
    counts = {'duplicate_split_rows': sum(len(rows[s]) - len(encoded[s]) for s in visible),
              'train_valid_triple_overlap': len(encoded['train'] & encoded['valid']),
              'candidate_target_edges_in_support': sum(tuple(map(int, v)) in encoded['train']
                                                       for v in links.reshape(-1, 3)),
              'negative_known_truth_collisions': sum(tuple(map(int, v)) in known
                                                     for v in links[:, 1:, :].reshape(-1, 3)),
              'duplicate_candidate_groups': sum(len(set(map(tuple, v.tolist()))) != len(v) for v in links),
              'wrong_positive_positions': 0, 'wrong_corruption_sides': 0,
              'self_loop_candidates': int((links[:, :, 0] == links[:, :, 1]).sum())}
    if split == 'test':
        counts.update(train_test_triple_overlap=len(encoded['train'] & encoded['test']),
                      valid_test_triple_overlap=len(encoded['valid'] & encoded['test']))
    seen_queries = set()
    for i, (source, side) in enumerate(zip(meta['source_indices'], meta['sides'])):
        if (source, side) in seen_queries or side not in ('head', 'tail'):
            raise ValueError('Repeated or unsupported source query')
        seen_queries.add((source, side))
        h, r, t = rows[split][source]
        expected = (e2i[h], e2i[t], r2i[r])
        counts['wrong_positive_positions'] += tuple(map(int, links[i, 0])) != expected
        fixed = (1, 2) if side == 'head' else (0, 2)
        counts['wrong_corruption_sides'] += int(np.any(links[i, :, fixed[0]] != expected[fixed[0]])
                                                or np.any(links[i, :, fixed[1]] != expected[fixed[1]]))
    if len(seen_queries) != 2 * len(rows[split]):
        raise ValueError('Some held-out head/tail queries were omitted')
    if any(counts.values()):
        raise ValueError('Nonzero data isolation counts: ' + repr(counts))
    return counts, links


def scenario_inputs(dataset, split, hop, model, mode, candidate_seed=2026, total=50,
                    validation_rows=None, cache_root='controlled/node_role_sparse_scenario_inputs_v1'):
    if split not in ('valid', 'test') or mode not in ('full', 'zero', 'grail'):
        raise ValueError('Unsupported node-context evaluation mode')
    if validation_rows is not None and split != 'valid':
        raise ValueError('Partial evaluation is restricted to the VALID implementation check')
    candidate, metadata = generate_candidates('.', dataset, split, candidate_seed, total)
    meta = json.loads(metadata.read_text())
    counts, links = isolation_counts(candidate, meta, dataset, split)
    shape = links.shape[:2]
    flat = links.reshape(-1, 3).copy()
    mapping = model.relation2id
    if set(meta['relations']) - set(mapping):
        raise ValueError('An evaluation relation is absent from the trained model')
    flat[:, 2] = np.asarray([mapping[r] for r in meta['relations']])[flat[:, 2]]
    indices = np.arange(len(flat)) if validation_rows is None else np.asarray(validation_rows, dtype=np.int64)
    if (not len(indices) or len(np.unique(indices)) != len(indices)
            or indices.min() < 0 or indices.max() >= len(flat)):
        raise ValueError('Invalid VALID verification subset')
    folder = Path('data') / dataset
    # graph_context reads train.txt only; no held-out triple becomes a message-passing edge.
    adjacency, support, incidence = graph_context(folder, meta['entities'], mapping)
    required = {'dataset': dataset, 'split': split, 'mode': mode, 'hop': hop,
        'candidate_sha256': sha256(candidate), 'candidate_metadata_sha256': sha256(metadata),
        'data_sha256': meta['data_sha256'], 'relation2id': mapping,
        'max_labels': model.gnn.max_label_value.tolist(), 'support_file': str(folder / 'train.txt'),
        'support_sha256': sha256(folder / 'train.txt'),
        'validation_subset_rows': None if validation_rows is None else indices.tolist(),
        'feature_policy': 'native_DRNL' if mode == 'grail' else 'all_node_context_' + mode,
        'source_sha256': {name: sha256(name) for name in (
            'controlled/sparse_node_scenario_inputs.py', 'controlled/sparse_node_input_archive.py', 'controlled/node_role_evaluation.py',
            'controlled/node_role_encoder.py', 'controlled/streaming_canonical_inputs.py',
            'controlled/canonical_inputs.py', 'controlled/role_context.py', 'controlled/evaluate_p2.py',
            'roughsets/evaluate_inductive.py')}}
    identity = hashlib.sha256(json.dumps(required, sort_keys=True).encode()).hexdigest()
    cache = Path(cache_root) / (dataset + '_' + split + '_' + mode + '_' + identity[:20] + '.npz')
    cache.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = cache.with_suffix('.json')
    with cache.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if cache.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest['contract'] != required or manifest['cache_sha256'] != sha256(cache):
                raise ValueError('Node-context scenario cache provenance changed')
        else:
            writer = NumericStreamWriter(cache)
            profiles = RelationProfiles(adjacency) if mode != 'grail' else None
            started, node_counts = time.time(), []
            try:
                for i, row in enumerate(indices):
                    h, t, r = map(int, flat[row])
                    graph, nodes = extract_graph_with_nodes(h, t, r, adjacency, support, incidence,
                                                            model.gnn.max_label_value, hop)
                    if mode != 'grail':
                        append_node_context(graph, nodes, profiles, h, t, r, mode)
                    writer.add(graph, r)
                    node_counts.append(graph.number_of_nodes())
                    if (i + 1) % 8192 == 0:
                        print(json.dumps({'dataset': dataset, 'split': split, 'mode': mode,
                            'extracted': i + 1, 'total': len(indices), 'unique': len(writer.keys),
                            'seconds': time.time() - started}), flush=True)
                writer.finish()
            finally:
                writer.close()
            manifest = {'contract': required, 'cache_sha256': sha256(cache),
                'unique_graph_keys': writer.keys, 'rows': len(indices), 'unique_graphs': len(writer.keys),
                'two_anchor_rows': int((np.asarray(node_counts) == 2).sum()),
                'isolation_statistics': counts, 'seconds': time.time() - started,
                'model_scored': False, 'support_and_context_from_train_only': True}
            atomic_json(manifest_path, manifest)
        inputs = load_inputs_lazy(cache, manifest['unique_graph_keys'])
    return inputs, shape, meta, cache, candidate, metadata, counts


def close_inputs(inputs):
    for value in inputs.arrays.values():
        if isinstance(value, np.memmap):
            value._mmap.close()
