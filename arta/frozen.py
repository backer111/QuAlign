"""Immutable input pools shared by every external adapter and checked by QRA."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_pool(directory):
    directory = Path(directory)
    info = json.loads((directory/"certificate.json").read_text())
    meta = info["source_metadata"]
    dataset, scene, part = directory.parts[-3:]
    expected = dataset + ("_ind" if scene=="inductive" else "")
    if (info["dataset"], info["scenario"], info["split"], meta["dataset"], meta["split"]) != (dataset,scene,part,expected,part):
        raise ValueError("Mismatched candidate pool")
    if info["support_file"] != "data/"+expected+"/train.txt":
        raise ValueError("Support must be TRAIN")
    # Fingerprints are generated only for runtime checkpoint consistency.
    for key, p in [("support",ROOT/info["support_file"]),("candidate",directory/"candidates.npz")]:
        info[key+"_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return info


def audit(directory):
    info = load_pool(directory)
    meta = info["source_metadata"]
    phase = info["split"]
    visible = ["train","valid"] + (["test"] if phase=="test" else [])
    assert meta["visible_splits"] == visible and not any(info["isolation_counts"].values())
    ids, rels = ({x:i for i,x in enumerate(meta[k])} for k in ("entities","relations"))
    def encode(split):
        lines = (ROOT/"data"/meta["dataset"]/(split+".txt")).read_text().splitlines()
        return [(ids[h],ids[t],rels[r]) for h,r,t in (x.split() for x in lines if x.strip())]
    parts = [encode(s) for s in visible]
    truth = set().union(*parts)
    assert len(truth) == sum(map(len,parts))
    queries = parts[-1]
    with np.load(directory/"candidates.npz",allow_pickle=False) as data:
        a, off = data["triples"],data["offsets"]
    assert len(queries)*2==len(off)-1==len(meta["sides"])==len(meta["source_indices"])
    assert off[0]==0 and off[-1]==len(a) and min(np.diff(off))>=2 and max(np.diff(off))<=50
    seen=set()
    for j,(idx,side) in enumerate(zip(meta["source_indices"],meta["sides"])):
        assert side in ("head","tail") and (idx,side) not in seen
        seen.add((idx,side))
        group = a[off[j]:off[j+1]]
        assert tuple(group[0])==queries[idx]
        fixed=1 if side=="head" else 0
        assert (group[:,fixed]==group[0,fixed]).all() and (group[:,2]==group[0,2]).all()
        neg=set(map(tuple,group[1:].tolist()))
        assert len(neg)==len(group)-1 and not truth.intersection(neg)
    return len(queries)*2


def check_native(directory, candidate, offsets, meta):
    locked = load_pool(directory)["source_metadata"]
    for name in ("entities","relations","sides","source_indices","dataset","split"):
        if meta[name]!=locked[name]:
            raise ValueError("Different candidate metadata: "+name)
    with np.load(directory/"candidates.npz") as a, np.load(candidate) as b:
        if not np.array_equal(a["triples"],b["triples"].reshape(-1,3)) or not np.array_equal(offsets,a["offsets"]):
            raise ValueError("Native candidate sequence differs from the common protocol")

