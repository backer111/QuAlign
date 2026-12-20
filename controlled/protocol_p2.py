"""Protocol 2: validation generation cannot inspect the test file.

The support graph is train.txt. Validation uses train+valid entity vocabulary
and truth filtering; the final test uses train+valid+test only for filtering.
Protocol 1 artifacts remain immutable exploratory records.
"""
from pathlib import Path
import json
import numpy as np
from controlled.protocol import read_triples, sha256, average_ranks, metrics


def generate_candidates(root, dataset, split, seed, total=50):
    if split not in ('valid', 'test'):
        raise ValueError('Only held-out validation or test splits are supported')
    if total < 2:
        raise ValueError('At least one negative candidate is required')
    root = Path(root)
    folder = root / 'data' / dataset
    visible = ['train', 'valid'] + (['test'] if split == 'test' else [])
    files = {s: folder / (s + '.txt') for s in visible}
    raw = {s: read_triples(p) for s, p in files.items()}
    entities = sorted({e for rows in raw.values() for h, r, t in rows for e in (h, t)})
    relations = sorted({r for rows in raw.values() for h, r, t in rows})
    e2i = {v: i for i, v in enumerate(entities)}
    r2i = {v: i for i, v in enumerate(relations)}
    known = set().union(*(set(rows) for rows in raw.values()))
    rng = np.random.RandomState(seed)
    queries, sides, indices = [], [], []
    for qi, (h, r, t) in enumerate(raw[split]):
        for side in ('head', 'tail'):
            allowed = [e for e in entities if e not in (h, t) and
                       ((e, r, t) if side == 'head' else (h, r, e)) not in known]
            if len(allowed) < total - 1:
                raise ValueError('Insufficient unique negatives: %s/%s/%d' % (dataset, side, qi))
            chosen = rng.choice(len(allowed), total - 1, replace=False)
            triples = [(h, r, t)] + [((allowed[j], r, t) if side == 'head'
                                    else (h, r, allowed[j])) for j in chosen]
            assert len(set(triples)) == total
            assert all(x not in known for x in triples[1:])
            queries.append([[e2i[a], e2i[b], r2i[c]] for a, c, b in triples])
            sides.append(side)
            indices.append(qi)
    if not queries:
        raise ValueError('No evaluation queries')
    out = root / 'controlled' / 'candidates'
    out.mkdir(parents=True, exist_ok=True)
    stem = '%s_%s_s%d_n%d_p2' % (dataset, split, seed, total)
    array_path, meta_path = out / (stem + '.npz'), out / (stem + '.json')
    meta = {'schema': 2, 'protocol': 'p2', 'dataset': dataset, 'split': split,
            'seed': seed, 'total_candidates': total, 'negatives': total - 1,
            'entities': entities, 'relations': relations, 'sides': sides,
            'source_indices': indices, 'data_sha256': {s: sha256(p) for s, p in files.items()},
            'visible_splits': visible, 'graph_edges': 'train.txt only',
            'filtering': '+'.join(visible) + ' known truths used solely to filter negatives',
            'rank': 'average among exactly equal scores; no positional advantage'}
    array = np.asarray(queries, dtype=np.int32)
    if array_path.exists():
        if json.loads(meta_path.read_text()) != meta:
            raise ValueError('Candidate metadata changed; use a new protocol version')
        if not np.array_equal(np.load(array_path)['triples'], array):
            raise ValueError('Existing candidate contents differ')
    else:
        np.savez_compressed(array_path, triples=array)
        meta_path.write_text(json.dumps(meta, indent=2))
    return array_path, meta_path
