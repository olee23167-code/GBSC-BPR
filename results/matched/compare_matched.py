"""Match the final stopping rule to Table 10 and match baselines to Table 17.
Run from the GBSC-BPR directory. Outputs stay beside this file. No tuning.
"""
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys
import numpy as np
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
ROOT=next(p for p in (Path.cwd(),*OUT.parents) if (p/'lifting.py').exists())
sys.path.insert(0,str(ROOT))
import lifting as lf
import sc_fagc as sc
from adaptive import read_pool, TEST, bm, base, scale

CIFAR={'CIFAR-10':'RGB-gradient','CIFAR-ResNet18':'ResNet18'}
METHODS=('E0.375','D12','SC-FAGC','kNN-SC','GB-Anchor','KMeans','BPR-NC')
selection=json.loads((lf.OUT/'selection.json').read_text('utf8'))
assert selection['stop']=='E0.375' and selection['depth']=='D12'

def matched_test(name,seed):
    x,y,ix=read_pool('test',name,seed)
    with np.load(sc.OUT/'feature_labels.npz') as z:
        np.testing.assert_array_equal(z['y'],y)
        np.testing.assert_array_equal(z['indices'],ix)
        labels={m:z[f'{CIFAR[name]}_{seed}_{m}'] for m in METHODS[2:]}
    state=lf.prepare(x,seed)
    old,_=lf.embedding(state,'A0.5')
    assert adjusted_rand_score(labels['BPR-NC'],bm.kmeans(scale.normalize(old),10,seed))==1
    for m in METHODS[:2]:
        embedding,t=lf.embedding(state,m)
        if m=='E0.375':
            stop=t
        labels[m]=bm.kmeans(scale.normalize(embedding),10,seed)
    return y,ix,labels,stop

def matched_block(name,seed):
    x,y,ix=lf.read_block(name,seed)
    with np.load(lf.archive(name,seed)) as z:
        np.testing.assert_array_equal(z['indices'],ix)
        np.testing.assert_array_equal(z['y'],y)
        stop=lf.choose_depth(z['ratios'],.375)
        labels={'D12':z['D12'],'E0.375':z[f'D{stop}'],'BPR-NC':z['A0.5']}
    # Same hyperparameters as Table 10 for each block. Reuse the saved labels
    # for the final method, its fixed-depth control, and the one-step baseline.
    nn,dist=sc.nearest(x.astype(float),seed,10)
    labels['SC-FAGC']=sc.fit(sc.bipartite(nn,dist,10),10)[0]
    labels['KMeans']=bm.kmeans(x,10,seed)
    for method in ('GB-Anchor','kNN-SC'):
        labels[method]=base.fit(x,method,seed,{})[0]
    return y,ix,labels,stop


# In a nearly discrete transport subproblem, coordinate scaling can stall.
# Retry only failed solves by Brent's method of the same log-column offsets.
# No change to entropy, size constraints or the 1e-8 scaling tolerance.
from scipy.special import softmax, expit, logsumexp
from scipy.optimize import brentq
original_transport=sc.transport

def guarded_transport(score,low,high,eps=.01):
    try:
        return original_transport(score,low,high,eps)
    except RuntimeError as exc:
        if 'Transport did not converge' not in str(exc):
            raise
    print('Retrying transport by coordinate root solving',flush=True)
    logp=(score-score.max(axis=1,keepdims=True))/eps
    shifts=np.zeros(score.shape[1])
    for _ in range(5000):
        for j in range(len(shifts)):
            others=np.delete(logp+shifts,j,axis=1)
            v=logp[:,j]-logsumexp(others,axis=1)
            mass=expit(v).sum()
            if low<=mass<=high:
                shifts[j]=0.
            else:
                target=low if mass<low else high
                shifts[j]=brentq(lambda value:expit(v+value).sum()-target,-v.max()-50,-v.min()+50)
        p=softmax(logp+shifts,axis=1)
        mass=p.sum(0)
        q=np.maximum(shifts,0.)
        v=np.minimum(shifts,0.)
        dq=np.maximum(q+np.log(low/np.maximum(mass,1e-240)),0)-q
        dv=np.minimum(v+np.log(high/np.maximum(mass,1e-240))-dq,0)-v
        if max(abs(dq).max(),abs(dv).max())<1e-8 and min(mass)>=low-1e-5 and max(mass)<=high+1e-5:
            return p
    raise RuntimeError('Unresolved dual coordinates')


def tune_neighbors():
    # The eight values come from Table 18. Only the two tuning blocks are
    # used to choose a single k, with the same selection criterion as Table 15.
    rows=[]
    for s in (0,1):
        for d in TEST:
            path=OUT/f'tune_{d}_{s}.npz'
            if not path.exists() or '--rerun' in sys.argv:
                x,y,ix=lf.read_block(d,s)
                nn,dist=sc.nearest(x.astype(float),s,max(sc.K_GRID))
                pred={f'k{k}':sc.fit(sc.bipartite(nn,dist,k),10)[0].astype(np.uint8) for k in sc.K_GRID}
                temp=path.with_suffix('.tmp.npz')
                np.savez_compressed(temp,y=y,indices=ix,**pred)
                temp.replace(path)
            with np.load(path) as z:
                for k in sc.K_GRID:
                    rows.append(dict(dataset=d,seed=s,k=k,**sc.score(z['y'],z[f'k{k}'],10)))
            print('tuning',d,s,flush=True)
    sc.save_csv(OUT/'sc_tuning.csv',rows)
    val={k:mean(r['ari'] for r in rows if r['k']==k) for k in sc.K_GRID}
    chosen=max(val,key=val.get)
    print('Selected k',chosen,val,flush=True)
    (OUT/'sc_selection.json').write_text(json.dumps(dict(k=chosen,mean_ari=val),indent=2),encoding='utf8')
    return chosen


def tuned_predictions(split,d,s,k,archive):
    if k==10:
        return archive['SC-FAGC']
    path=OUT/f'tuned_k{k}_{split}_{d}_{s}.npz'
    if not path.exists() or '--rerun' in sys.argv:
        x,y,ix=read_pool('test',d,s) if split=='test' else lf.read_block(d,s)
        np.testing.assert_array_equal(ix,archive['indices'])
        np.testing.assert_array_equal(y,archive['y'])
        nn,dist=sc.nearest(x.astype(float),s,k)
        p=sc.fit(sc.bipartite(nn,dist,k),10)[0]
        temp=path.with_suffix('.tmp.npz')
        np.savez_compressed(temp,labels=p.astype(np.uint8),indices=ix)
        temp.replace(path)
    with np.load(path) as z:
        np.testing.assert_array_equal(z['indices'],archive['indices'])
        return z['labels']

def run():
    sc.transport=guarded_transport
    k=tune_neighbors()
    all_methods=(*METHODS,'SC-FAGC-tuned')
    rows=[]
    inputs=[('test',d,s) for s in range(5) for d in CIFAR]
    inputs.extend(('check',d,s) for s in (2,3,4) for d in TEST)
    for split,d,s in inputs:
        file=OUT/f'{split}_{d}_{s}.npz'
        if not file.exists() or '--rerun' in sys.argv:
            y,ix,lab,stop=(matched_test if split=='test' else matched_block)(d,s)
            tmp=file.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,y=y,indices=ix,steps=stop,**{m:lab[m].astype(np.uint8) for m in METHODS})
            tmp.replace(file)
        with np.load(file) as z:
            y=z['y']
            assert len(y)==len(np.unique(z['indices']))==10000
            for m in all_methods:
                pred=tuned_predictions(split,d,s,k,z) if m=='SC-FAGC-tuned' else z[m]
                assert pred.shape==y.shape
                steps={'E0.375':int(z['steps']),'D12':12,'BPR-NC':1}.get(m,'')
                rows.append(dict(split=split,dataset=d,seed=s,method=m,steps=steps,clusters=len(np.unique(pred)),**sc.score(y,pred,10)))
        print(split,d,s,'ARI',*[f"{r['ari']:.4f}" for r in rows[-len(all_methods):]],flush=True)
    assert len(rows)==200
    sc.save_csv(OUT/'runs.csv',rows)
    summary=[]
    for split,names in [('test',list(CIFAR)),('check',list(TEST))]:
        for d in [*names,'ALL']:
            for m in all_methods:
                a=[r for r in rows if r['split']==split and r['method']==m and d in (r['dataset'],'ALL')]
                e=[r for r in rows if r['split']==split and r['method']=='E0.375' and d in (r['dataset'],'ALL')]
                assert [(u['dataset'],u['seed']) for u in e]==[(u['dataset'],u['seed']) for u in a]
                diffs=[r['ari']-q['ari'] for q,r in zip(a,e)]
                line=dict(split=split,dataset=d,method=m,n=len(a))
                for k in ('ari','nmi','acc'):
                    line[k]=mean(r[k] for r in a)
                    line[k+'_sd']=stdev(r[k] for r in a)
                line.update(stop_minus_method=mean(diffs),stop_wins=sum(v>1e-12 for v in diffs))
                summary.append(line)
    sc.save_csv(OUT/'summary.csv',summary)

if __name__=='__main__':
    with threadpool_limits(1):
        try:
            run()
        finally:
            sc.transport=original_transport
