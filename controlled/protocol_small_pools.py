"""Unique filtered candidates, capped by the available pool; no query is dropped."""
from pathlib import Path
import json
import numpy as np
from controlled.protocol import read_triples, sha256
from controlled.ranking_diagnostics import per_query


def generate_candidates(root, dataset, split, seed, total_cap=50):
    if split not in ('valid', 'test') or total_cap < 2:
        raise ValueError('Invalid small-pool evaluation request')
    root = Path(root); folder = root / 'data' / dataset
    visible = ['train', 'valid'] + (['test'] if split == 'test' else [])
    files = {s: folder / (s + '.txt') for s in visible}
    raw = {s: read_triples(p) for s, p in files.items()}
    entities = sorted({e for rows in raw.values() for h, r, t in rows for e in (h, t)})
    relations = sorted({r for rows in raw.values() for h, r, t in rows})
    entity, relation = {s: i for i, s in enumerate(entities)}, {s: i for i, s in enumerate(relations)}
    known = set.union(*(set(rows) for rows in raw.values()))
    rng = np.random.RandomState(seed); triples, offsets, sides, indices = [], [0], [], []
    for i, (h, r, t) in enumerate(raw[split]):
        for side in ('head', 'tail'):
            allowed = [e for e in entities if e not in (h, t) and
                       ((e, r, t) if side == 'head' else (h, r, e)) not in known]
            count = min(total_cap - 1, len(allowed))
            if count == 0:
                raise ValueError('A query has no eligible negative; no silent query exclusion is allowed')
            selected = rng.choice(len(allowed), count, replace=False)
            group = [(h, r, t)] + [((allowed[j], r, t) if side == 'head' else (h, r, allowed[j])) for j in selected]
            if len(set(group)) != len(group) or any(row in known for row in group[1:]):
                raise ValueError('A duplicate/known-true negative entered the small-pool candidates')
            triples.extend([[entity[a], entity[b], relation[c]] for a, c, b in group])
            offsets.append(len(triples)); sides.append(side); indices.append(i)
    array, offsets = np.asarray(triples, dtype=np.int32), np.asarray(offsets, dtype=np.int64)
    metadata = {'protocol': 'unique_available_cap_v1', 'dataset': dataset, 'split': split,
                'seed': seed, 'total_candidate_cap': total_cap, 'entities': entities, 'relations': relations,
                'sides': sides, 'source_indices': indices, 'candidate_counts': np.diff(offsets).tolist(),
                'visible_splits': visible, 'data_sha256': {s: sha256(p) for s, p in files.items()},
                'graph_edges': 'train.txt only', 'short_pool_policy': 'use every eligible unique negative; keep the query',
                'self_loop_negative_policy': 'excluded, as in protocol p2'}
    directory = root / 'controlled/candidates_small_pool_v1'; directory.mkdir(parents=True, exist_ok=True)
    path = directory / ('%s_%s_s%d_cap%d.npz' % (dataset, split, seed, total_cap)); meta = path.with_suffix('.json')
    if path.exists():
        previous = np.load(path)
        if (json.loads(meta.read_text()) != metadata or not np.array_equal(previous['triples'], array)
                or not np.array_equal(previous['offsets'], offsets)):
            raise ValueError('Existing small-pool candidates changed')
    else:
        np.savez_compressed(path, triples=array, offsets=offsets); meta.write_text(json.dumps(metadata, indent=2))
    return path, meta


def query_rows(scores, offsets, secondary=None):
    scores, offsets = np.asarray(scores), np.asarray(offsets)
    if offsets[0] != 0 or offsets[-1] != len(scores) or np.any(np.diff(offsets) < 2):
        raise ValueError('Misaligned or empty ragged candidate group')
    rows = [per_query(scores[a:b][None, :], None if secondary is None else np.asarray(secondary)[a:b][None, :])
            for a, b in zip(offsets[:-1], offsets[1:])]
    return {name: np.concatenate([row[name] for row in rows]) for name in rows[0]}


def summarize(scores, offsets, secondary=None):
    return {name: float(values.mean()) for name, values in query_rows(scores, offsets, secondary).items()}


def balanced_indices(metadata, offsets, seed):
    source, sides = np.asarray(metadata['source_indices']), np.asarray(metadata['sides'])
    offsets = np.asarray(offsets); rng = np.random.RandomState(seed)
    positive, negative = [], []
    for original in np.unique(source):
        rows = np.flatnonzero(source == original)
        if len(rows) != 2 or set(sides[rows]) != {'head', 'tail'}:
            raise ValueError('Every truth needs its head and tail query')
        rows = rows[np.argsort(sides[rows])]; row = int(rows[rng.randint(2)])
        positive.append(offsets[row]); negative.append(offsets[row] + rng.randint(1, offsets[row + 1] - offsets[row]))
    return np.asarray(positive), np.asarray(negative)
