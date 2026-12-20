"""The existing numeric graph format, written and read with bounded graph RAM.

Canonical keys and first-occurrence ordering are unchanged. DGL graphs are
materialized only for the current extraction or scoring batch.
"""
from pathlib import Path
import numpy as np
import torch
import dgl
from controlled.canonical_inputs import canonical_graph
from controlled.numeric_input_loader import mapped_arrays


def graph_arrays(graph):
    source, target = graph.edges()
    return {'feat': graph.ndata['feat'].detach().cpu().numpy(),
            'anchor': graph.ndata['id'].detach().cpu().numpy(),
            'source': source.detach().cpu().numpy(),
            'target': target.detach().cpu().numpy(),
            'edge_type': graph.edata['type'].detach().cpu().numpy(),
            'edge_label': graph.edata['label'].detach().cpu().numpy()}


class NumericStreamWriter:
    def __init__(self, path):
        self.path = Path(path)
        if self.path.exists():
            raise ValueError('A completed numeric input archive already exists')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.spool = self.path.with_name(self.path.stem + '.stream-building')
        self.spool.mkdir(exist_ok=False)
        self.handles, self.specifications = {}, {}
        self.node_offsets, self.edge_offsets = [0], [0]
        self.keys, self.relations, self.inverse, self.lookup = [], [], [], {}

    def add(self, graph, relation):
        key, clean = canonical_graph(graph, int(relation))
        if key not in self.lookup:
            index = len(self.keys)
            arrays = graph_arrays(clean)
            for name, value in arrays.items():
                specification = (value.dtype.str, value.shape[1:])
                if name not in self.handles:
                    self.handles[name] = (self.spool / (name + '.raw')).open('xb')
                    self.specifications[name] = specification
                elif self.specifications[name] != specification:
                    raise ValueError('A graph changed the numeric feature schema')
                np.ascontiguousarray(value).tofile(self.handles[name])
            self.lookup[key] = index
            self.keys.append(key)
            self.relations.append(int(relation))
            self.node_offsets.append(self.node_offsets[-1] + clean.number_of_nodes())
            self.edge_offsets.append(self.edge_offsets[-1] + clean.number_of_edges())
        self.inverse.append(self.lookup[key])
        return key

    def finish(self):
        if not self.keys:
            raise ValueError('No graph inputs were recorded')
        for handle in self.handles.values():
            handle.close()
        values = {}
        for name, (dtype, trailing) in self.specifications.items():
            total = self.node_offsets[-1] if name in ('feat', 'anchor') else self.edge_offsets[-1]
            shape = (total,) + trailing
            values[name] = (np.memmap(self.spool / (name + '.raw'), dtype=dtype, mode='r', shape=shape)
                            if total else np.empty(shape, dtype=dtype))
        values.update(node_offsets=np.asarray(self.node_offsets, dtype=np.int64),
                      edge_offsets=np.asarray(self.edge_offsets, dtype=np.int64),
                      relations=np.asarray(self.relations, dtype=np.int64),
                      inverse=np.asarray(self.inverse, dtype=np.int64))
        temporary = self.path.with_name(self.path.stem + '.stream-building.npz')
        np.savez_compressed(temporary, **values)
        temporary.replace(self.path)
        for value in values.values():
            if isinstance(value, np.memmap):
                value._mmap.close()
        for name in self.specifications:
            (self.spool / (name + '.raw')).unlink()
        self.spool.rmdir()
        return self.path

    def close(self):
        # An interrupted spool is retained for diagnosis, never reused silently.
        for handle in self.handles.values():
            if not handle.closed:
                handle.close()


class LazyGraphs:
    def __init__(self, arrays, keys):
        self.arrays, self.keys = arrays, keys

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        data = self.arrays
        ns, ne = data['node_offsets'][index:index + 2]
        es, ee = data['edge_offsets'][index:index + 2]
        graph = dgl.DGLGraph()
        graph.add_nodes(int(ne - ns))
        if ee > es:
            graph.add_edges(data['source'][es:ee].copy(), data['target'][es:ee].copy())
        graph.ndata['feat'] = torch.from_numpy(data['feat'][ns:ne].copy())
        graph.ndata['id'] = torch.from_numpy(data['anchor'][ns:ne].copy())
        graph.edata['type'] = torch.from_numpy(data['edge_type'][es:ee].copy()).long()
        graph.edata['label'] = torch.from_numpy(data['edge_label'][es:ee].copy()).long()
        key, clean = canonical_graph(graph, int(data['relations'][index]))
        if key != self.keys[index]:
            raise ValueError('Lazy numeric graph round trip changed a canonical input')
        return clean


class LazyCanonicalInputs:
    def __init__(self, path, keys, unpacked_root='controlled/numeric_inputs_unpacked_v2'):
        self.arrays = mapped_arrays(path, unpacked_root)
        data = self.arrays
        self.keys = list(keys)
        self.relations = data['relations'].copy()
        self.inverse = data['inverse'].copy()
        if len(self.relations) != len(self.keys):
            raise ValueError('Canonical relation/key counts differ')
        for name, total in (('node_offsets', len(data['feat'])), ('edge_offsets', len(data['source']))):
            offsets = data[name]
            if (len(offsets) != len(self.keys) + 1 or offsets[0] != 0 or offsets[-1] != total
                    or (np.diff(offsets) < 0).any()):
                raise ValueError('Invalid canonical graph offsets')
        if (self.inverse.ndim != 1 or not len(self.inverse) or self.inverse.min() < 0
                or self.inverse.max() >= len(self.keys)):
            raise ValueError('Invalid canonical inverse index')
        self.graphs = LazyGraphs(data, self.keys)


def load_inputs_lazy(path, keys, unpacked_root='controlled/numeric_inputs_unpacked_v2'):
    return LazyCanonicalInputs(path, keys, unpacked_root)
