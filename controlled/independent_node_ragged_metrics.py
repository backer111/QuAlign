"""Independent NumPy metrics for fixed or variable-size candidate groups."""
from pathlib import Path
import json,hashlib,argparse
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calculate(path,decimals=8):
    with np.load(path,allow_pickle=False) as saved:
        raw=saved['raw_scores'].copy();source=saved['source_indices'].copy();indices=saved['input_indices'].reshape(-1).copy()
        positive=saved['binary_positive_indices'].copy();negative=saved['binary_negative_indices'].copy();labels=saved['binary_labels'].copy()
        if 'offsets' in saved:offsets=saved['offsets'].copy()
        elif raw.ndim==2:offsets=np.arange(len(raw)+1,dtype=np.int64)*raw.shape[1]
        else:raise ValueError('Flat scores require explicit candidate offsets')
    raw=raw.reshape(-1);scores=raw if decimals is None else np.round(raw,decimals)
    if not np.isfinite(scores).all() or len(indices)!=len(scores) or indices.min()<0:raise ValueError('Invalid complete-input score archive')
    sizes=np.diff(offsets)
    if offsets.ndim!=1 or offsets[0]!=0 or offsets[-1]!=len(scores) or np.any(sizes<2) or len(source)!=len(sizes):raise ValueError('Invalid variable-size candidate groups')
    truth=scores[offsets[:-1]];expanded=np.repeat(truth,sizes)
    greater=np.add.reduceat((scores>expanded).astype(np.int64),offsets[:-1]);equal=np.add.reduceat((scores==expanded).astype(np.int64),offsets[:-1])
    best=1+greater;worst=best+equal-1;ranks=(best+worst)/2
    if np.any(worst>sizes) or np.any(equal<1):raise ValueError('Rank outside its candidate group')
    harmonic=np.r_[0.,np.cumsum(1/np.arange(1,int(sizes.max())+1))]
    metrics={'MRR':float(np.mean(1/ranks))};expected={'MRR':float(np.mean((harmonic[worst]-harmonic[best-1])/equal))}
    chance={'MRR':float(np.mean(harmonic[sizes]/sizes))}
    for k in [1,3,5,10]:
        metrics['Hits@%d'%k]=float(np.mean(ranks<=k));expected['Hits@%d'%k]=float(np.mean(np.clip(k-best+1,0,equal)/equal));chance['Hits@%d'%k]=float(np.mean(np.minimum(k,sizes)/sizes))
    if not np.array_equal(labels,np.r_[np.ones(len(positive)),np.zeros(len(negative))]) or len(positive)!=len(negative) or not len(positive):raise ValueError('Wrong balanced labels/order')
    if np.any(positive<0) or np.any(negative<0) or np.any(positive>=len(scores)) or np.any(negative>=len(scores)):raise ValueError('Binary sample index outside candidate archive')
    binary=scores[np.r_[positive,negative]];values,groups=np.unique(binary,return_inverse=True)
    p=np.bincount(groups,weights=labels,minlength=len(values));n=np.bincount(groups,weights=1-labels,minlength=len(values))
    metrics['ROC-AUC']=float(np.sum(p*(np.cumsum(n)-n+.5*n))/(p.sum()*n.sum()))
    desc_p,desc_n=p[::-1],n[::-1];precision=np.cumsum(desc_p)/np.cumsum(desc_p+desc_n)
    metrics['AP']=float(np.sum(precision*desc_p)/desc_p.sum())
    unique,first,inverse=np.unique(indices,return_index=True,return_inverse=True)
    if not np.array_equal(raw,raw[first][inverse]):raise ValueError('Identical complete inputs received different raw scores')
    positive_inputs=indices[offsets[:-1]];same=indices==np.repeat(positive_inputs,sizes);same_counts=np.add.reduceat(same.astype(np.int64),offsets[:-1]);minimum_rank=(same_counts+1)/2
    if np.any(ranks<minimum_rank):raise ValueError('A rank beats its identical-input bound')
    diagnostics={'positive_tie_query_fraction':float(np.mean(equal>1)),'mean_tie_size_around_truth':float(np.mean(equal)),'all_candidates_tied_query_fraction':float(np.mean(equal==sizes)),
        'positive_identical_input_query_fraction':float(np.mean(same_counts>1)),'optimistic_mrr_upper_bound_from_identical_inputs':float(np.mean(1/minimum_rank)),'optimistic_hits10_upper_bound_from_identical_inputs':float(np.mean(minimum_rank<=10))}
    return {'metrics':metrics,'expected_uniform_tie_metrics':expected,'uniform_random_rank_reference':chance,'diagnostics':diagnostics,'queries':len(sizes),'candidate_occurrences':len(scores),'candidate_count_histogram':{str(int(v)):int(c) for v,c in zip(*np.unique(sizes,return_counts=True))}}


def check_report(report,computed,raw=False):
    rank=report['raw_rank_sensitivity'] if raw else report['rank'];binary=report['raw_binary_sensitivity'] if raw else report['balanced_binary']
    expected={'MRR':rank['realistic_mrr'],'ROC-AUC':binary['auc'],'AP':binary['auc_pr']}
    expected.update({'Hits@%d'%k:rank['realistic_hits@%d'%k] for k in [1,3,5,10]})
    if any(abs(computed['metrics'][k]-v)>1e-12 for k,v in expected.items()):raise ValueError('Independent metrics differ from the score-time report')
    uniform={'MRR':rank['expected_mrr_under_uniform_tie_permutations']}
    uniform.update({'Hits@%d'%k:rank['expected_hits@%d_under_uniform_tie_permutations'%k] for k in [1,3,5,10]})
    if any(abs(computed['expected_uniform_tie_metrics'][k]-v)>1e-12 for k,v in uniform.items()):raise ValueError('Expected tie sensitivity differs')


def self_check():
    from build_node_role_rank_outputs_v1 import calculate as fixed
    root=Path(__file__).resolve().parent
    inventory=json.loads((root/'audit/node-role-cross-fold-evidence-v1-inventory.json').read_text());base=root/'audit/node-role-cross-fold-evidence-v1';count=0
    for case in inventory['cases']:
        folder=base/case['output'];history=json.loads((folder/'history.json').read_text())
        for row in history:
            path=folder/'epochs'/('epoch-%03d.npz'%row['epoch'])
            for decimals in [8,None]:
                a,_,_,sensitivity=fixed(path,decimals);b=calculate(path,decimals)
                if any(abs(a[k]-b['metrics'][k])>1e-12 for k in a) or any(abs(sensitivity[k]-b['expected_uniform_tie_metrics'][k])>1e-12 for k in sensitivity):raise ValueError('Ragged calculator disagrees on a real VALID archive')
            count+=1
    # Deliberately unequal group sizes, including all-tied and last-rank cases.
    groups=[np.r_[2.,3.,2.,np.zeros(10)],np.zeros(26),np.r_[-1.,np.zeros(28)],np.r_[1.,np.zeros(49)]]
    flat=np.concatenate(groups);offsets=np.r_[0,np.cumsum([len(g) for g in groups])];path=root/'audit/ragged-metric-hand-fixture-v1.npz'
    np.savez_compressed(path,raw_scores=flat,offsets=offsets,input_indices=np.arange(len(flat)),source_indices=np.array([0,0,1,1]),binary_positive_indices=offsets[[0,2]],binary_negative_indices=offsets[[0,2]]+1,binary_labels=np.array([1,1,0,0]))
    result=calculate(path);expected_mrr=(.4+2/27+1/29+1)/4
    if abs(result['metrics']['MRR']-expected_mrr)>1e-12 or result['metrics']['Hits@1']!=.25 or result['metrics']['Hits@10']!=.5:raise ValueError('Hand-calculated variable-pool fixture failed')
    evidence={'status':'passed','actual_valid_archives':count,'raw_and_round8_verified':True,'variable_pool_sizes':[13,26,29,50],'hand_fixture_expected_mrr':expected_mrr,'hand_fixture_sha256':sha(path),'test_scores_used':False}
    (root/'audit/ragged-local-metric-verification-v1.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--self-check',action='store_true');ap.add_argument('--scores');args=ap.parse_args()
    if args.self_check:self_check()
    elif args.scores:print(json.dumps(calculate(args.scores),indent=2))
