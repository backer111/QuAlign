"""Complete node inputs, preserving every query when a negative pool is small."""
from pathlib import Path
import fcntl,hashlib,json,time
import numpy as np
from controlled.protocol import read_triples
from controlled.protocol_small_pools import generate_candidates
from controlled.evaluate_p2 import graph_context
from controlled.node_role_evaluation import extract_graph_with_nodes
from controlled.node_role_encoder import append_node_context
from controlled.role_context import RelationProfiles
from controlled.sparse_node_input_archive import SparseNodeStreamWriter,load_sparse_inputs_lazy
from controlled.numeric_input_loader import sha256
from controlled.artifact_io import atomic_json


def isolation_counts(candidate,meta,dataset,split):
    visible=['train','valid']+(['test'] if split=='test' else [])
    if meta['visible_splits']!=visible or meta['split']!=split:raise ValueError('Wrong candidate visibility')
    files={s:Path('data')/dataset/(s+'.txt') for s in visible};rows={s:read_triples(p) for s,p in files.items()}
    if {s:sha256(p) for s,p in files.items()}!=meta['data_sha256']:raise ValueError('Candidate/source data changed')
    entity={n:i for i,n in enumerate(meta['entities'])};relation={n:i for i,n in enumerate(meta['relations'])}
    encoded={s:{(entity[h],entity[t],relation[r]) for h,r,t in values} for s,values in rows.items()};known=set.union(*encoded.values())
    with np.load(candidate,allow_pickle=False) as saved:links=saved['triples'].copy();offsets=saved['offsets'].copy()
    if links.ndim!=2 or links.shape[1]!=3 or offsets.ndim!=1 or offsets[0]!=0 or offsets[-1]!=len(links) or len(offsets)!=len(meta['source_indices'])+1:raise ValueError('Malformed ragged candidate offsets')
    sizes=np.diff(offsets)
    if np.any(sizes<2) or np.any(sizes>meta['total_candidate_cap']) or not np.array_equal(sizes,np.asarray(meta['candidate_counts'])):raise ValueError('Query omitted or candidate cap violated')
    negatives=np.ones(len(links),dtype=bool);negatives[offsets[:-1]]=False
    counts={'duplicate_split_rows':sum(len(rows[s])-len(encoded[s]) for s in visible),
        'train_valid_triple_overlap':len(encoded['train']&encoded['valid']),
        'candidate_target_edges_in_support':sum(tuple(map(int,v)) in encoded['train'] for v in links),
        'negative_known_truth_collisions':sum(tuple(map(int,v)) in known for v in links[negatives]),
        'duplicate_candidate_groups':sum(len(set(map(tuple,links[a:b].tolist())))!=b-a for a,b in zip(offsets[:-1],offsets[1:])),
        'wrong_positive_positions':0,'wrong_corruption_sides':0,'self_loop_candidates':int((links[:,0]==links[:,1]).sum())}
    if split=='test':counts.update(train_test_triple_overlap=len(encoded['train']&encoded['test']),valid_test_triple_overlap=len(encoded['valid']&encoded['test']))
    seen=set()
    for i,(source,side) in enumerate(zip(meta['source_indices'],meta['sides'])):
        if side not in ['head','tail'] or (source,side) in seen:raise ValueError('Repeated/unsupported held-out query')
        seen.add((source,side));h,r,t=rows[split][source];expected=(entity[h],entity[t],relation[r]);group=links[offsets[i]:offsets[i+1]]
        counts['wrong_positive_positions']+=tuple(map(int,group[0]))!=expected
        fixed=(1,2) if side=='head' else (0,2)
        counts['wrong_corruption_sides']+=int(any(np.any(group[:,k]!=expected[k]) for k in fixed))
    if len(seen)!=2*len(rows[split]):raise ValueError('Held-out queries were dropped')
    counts={key:int(value) for key,value in counts.items()}
    if any(counts.values()):raise ValueError('Nonzero actual data isolation counts: '+repr(counts))
    return counts,links,offsets


def scenario_inputs(dataset,split,hop,model,mode,candidate_seed=2026,total=50,validation_rows=None,cache_root='controlled/node_role_ragged_scenario_inputs'):
    if split not in ['valid','test'] or mode not in ['grail','zero','full']:raise ValueError('Unsupported node-input schema')
    if validation_rows is not None and split!='valid':raise ValueError('Partial scoring is restricted to VALID verification')
    candidate,metadata=generate_candidates('.',dataset,split,candidate_seed,total);meta=json.loads(metadata.read_text())
    counts,flat,offsets=isolation_counts(candidate,meta,dataset,split);mapping=model.relation2id
    if set(meta['relations'])-set(mapping):raise ValueError('Untrained relation in evaluation graph')
    flat=flat.copy();flat[:,2]=np.asarray([mapping[r] for r in meta['relations']])[flat[:,2]]
    indices=np.arange(len(flat)) if validation_rows is None else np.asarray(validation_rows,dtype=np.int64)
    if not len(indices) or len(np.unique(indices))!=len(indices) or indices.min()<0 or indices.max()>=len(flat):raise ValueError('Bad verification subset')
    folder=Path('data')/dataset
    adjacency,support,incidence=graph_context(folder,meta['entities'],mapping)
    required={'dataset':dataset,'split':split,'mode':mode,'hop':hop,'candidate_sha256':sha256(candidate),'candidate_metadata_sha256':sha256(metadata),
        'data_sha256':meta['data_sha256'],'relation2id':mapping,'max_labels':model.gnn.max_label_value.tolist(),'support_file':str(folder/'train.txt'),'support_sha256':sha256(folder/'train.txt'),
        'validation_subset_rows':None if validation_rows is None else indices.tolist(),'feature_policy':'native_DRNL' if mode=='grail' else 'all_node_context_'+mode,
        'source_sha256':{p:sha256(p) for p in ['controlled/node_role_ragged_scenario_inputs.py','controlled/protocol_small_pools.py','controlled/sparse_node_input_archive.py','controlled/node_role_evaluation.py','controlled/node_role_encoder.py','controlled/canonical_inputs.py','controlled/role_context.py','controlled/evaluate_p2.py','roughsets/evaluate_inductive.py']}}
    identity=hashlib.sha256(json.dumps(required,sort_keys=True).encode()).hexdigest();cache=Path(cache_root)/(dataset+'_'+split+'_'+mode+'_'+identity[:20]+'.npz');cache.parent.mkdir(parents=True,exist_ok=True)
    manifest_path=cache.with_suffix('.json')
    with cache.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if cache.exists():
            manifest=json.loads(manifest_path.read_text())
            if manifest['contract']!=required or manifest['cache_sha256']!=sha256(cache):raise ValueError('Cached complete inputs changed')
        else:
            writer=SparseNodeStreamWriter(cache);profiles=RelationProfiles(adjacency) if mode!='grail' else None;started=time.time();nodes=[]
            try:
                for i,index in enumerate(indices):
                    h,t,r=map(int,flat[index]);graph,ids=extract_graph_with_nodes(h,t,r,adjacency,support,incidence,model.gnn.max_label_value,hop)
                    if mode!='grail':append_node_context(graph,ids,profiles,h,t,r,mode)
                    writer.add(graph,r);nodes.append(graph.number_of_nodes())
                    if (i+1)%8192==0:print(json.dumps({'dataset':dataset,'split':split,'mode':mode,'extracted':i+1,'total':len(indices),'unique':len(writer.keys),'seconds':time.time()-started}),flush=True)
                writer.finish()
            finally:writer.close()
            manifest={'contract':required,'cache_sha256':sha256(cache),'unique_graph_keys':writer.keys,'rows':len(indices),'unique_graphs':len(writer.keys),
                'two_anchor_rows':int((np.asarray(nodes)==2).sum()),'isolation_statistics':counts,'seconds':time.time()-started,'model_scored':False,'support_and_context_from_train_only':True}
            atomic_json(manifest_path,manifest)
        inputs=load_sparse_inputs_lazy(cache,manifest['unique_graph_keys'])
    return inputs,offsets,meta,cache,candidate,metadata,counts
