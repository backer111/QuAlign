"""Read unchanged canonical graph archives without repeatedly decompressing them.

The original frozen loader remains unchanged. Each archive array is unpacked
once and memory mapped; every reconstructed graph still verifies its saved key.
"""
from pathlib import Path
import fcntl
import hashlib
import json
import zipfile
import numpy as np
import torch
import dgl
from controlled.canonical_inputs import CanonicalGNNInputs, canonical_graph

ARRAYS = ('node_offsets', 'edge_offsets', 'feat', 'anchor', 'source', 'target',
          'edge_type', 'edge_label', 'relations', 'inverse')


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def mapped_arrays(path, unpacked_root='controlled/numeric_inputs_unpacked_v2'):
    digest = sha256(path)
    folder = Path(unpacked_root) / digest
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'unpack.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = folder / 'complete.json'
        if not manifest.exists():
            hashes = {}
            with zipfile.ZipFile(path) as archive:
                if set(archive.namelist()) != {name + '.npy' for name in ARRAYS}:
                    raise ValueError('Unexpected graph archive members')
                for name in ARRAYS:
                    destination = folder / (name + '.npy')
                    temporary = destination.with_suffix('.npy.building')
                    value = hashlib.sha256()
                    with archive.open(name + '.npy') as source, temporary.open('wb') as target:
                        while True:
                            block = source.read(1024 * 1024)
                            if not block:
                                break
                            target.write(block)
                            value.update(block)
                    temporary.replace(destination)
                    hashes[name] = value.hexdigest()
            temporary = manifest.with_suffix('.json.building')
            temporary.write_text(json.dumps({'archive_sha256': digest, 'array_sha256': hashes}, indent=2))
            temporary.replace(manifest)
        saved = json.loads(manifest.read_text())
        if saved['archive_sha256'] != digest:
            raise ValueError('Unpacked array provenance changed')
    # Verify complete files before mapping, including reuse after a restart.
    for name in ARRAYS:
        if sha256(folder / (name + '.npy')) != saved['array_sha256'][name]:
            raise ValueError('Unpacked numeric array changed: ' + name)
    return {name: np.load(folder / (name + '.npy'), mmap_mode='r', allow_pickle=False)
            for name in ARRAYS}


def load_inputs_mapped(path, expected_keys, unpacked_root='controlled/numeric_inputs_unpacked_v2'):
    data = mapped_arrays(path, unpacked_root)
    relations = data['relations']
    if len(relations) != len(expected_keys):
        raise ValueError('Graph/key counts differ')
    for offsets, total in ((data['node_offsets'], len(data['feat'])),
                           (data['edge_offsets'], len(data['source']))):
        if len(offsets) != len(relations) + 1 or offsets[0] != 0 or offsets[-1] != total:
            raise ValueError('Invalid canonical graph offsets')
        if (np.diff(offsets) < 0).any():
            raise ValueError('Nonmonotonic graph offsets')
    inputs = CanonicalGNNInputs([], [])
    for i, relation in enumerate(relations):
        ns, ne = data['node_offsets'][i:i + 2]
        es, ee = data['edge_offsets'][i:i + 2]
        graph = dgl.DGLGraph()
        graph.add_nodes(int(ne - ns))
        if ee > es:
            graph.add_edges(data['source'][es:ee].copy(), data['target'][es:ee].copy())
        graph.ndata['feat'] = torch.from_numpy(data['feat'][ns:ne].copy())
        graph.ndata['id'] = torch.from_numpy(data['anchor'][ns:ne].copy())
        graph.edata['type'] = torch.from_numpy(data['edge_type'][es:ee].copy()).long()
        graph.edata['label'] = torch.from_numpy(data['edge_label'][es:ee].copy()).long()
        key, clean = canonical_graph(graph, int(relation))
        if key != expected_keys[i]:
            raise ValueError('Numeric graph-cache round trip changed an input')
        inputs.graphs.append(clean)
        inputs.relations.append(int(relation))
        inputs.keys.append(key)
        if (i + 1) % 8192 == 0:
            print(json.dumps({'loader': 'mapped_v2', 'graphs_verified': i + 1,
                              'graphs_total': len(relations)}), flush=True)
    inputs.inverse = data['inverse'].copy()
    if inputs.inverse.min() < 0 or inputs.inverse.max() >= len(inputs.graphs):
        raise ValueError('Corrupt canonical graph inverse index')
    return inputs
