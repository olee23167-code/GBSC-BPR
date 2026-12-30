"""Exploratory fusion after observing DINO40 K-means. Fixed 1:1 blocks, no label fitting."""
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import normalize
import argparse
from transfer import OUT, SETS, SEEDS, inputs, bm, lf, scale, audit

def fit(x,seed):
    state=lf.prepare(x,seed)
    u=normalize(x)
    def cluster(z):
        return bm.kmeans(z,10,seed).astype(np.uint8)
    labels={'UnitKMeans':cluster(u)}
    for rule,arm in [('D1','Fusion1'),('D12','Fusion12'),('E0.375','FusionAuto')]:
        emb,t=lf.embedding(state,rule)
        v=scale.normalize(emb)
        labels[arm]=cluster(np.column_stack([u,v]))
        if rule=='E0.375':
            labels['reference']=cluster(v)
            labels['steps']=t
    return labels


def run(audit_only,resume,summarize=False):
    # Always require a complete, consistent main experiment before using its references.
    audit()
    if not audit_only and not summarize:
        for name in SETS:
            for seed in SEEDS:
                path=OUT/f'fusion_{name}_{seed}.npz'
                if resume and path.exists():
                    continue
                x,_,ix=inputs(name,seed)
                labels=fit(x,seed)
                tmp=path.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,indices=ix,**labels)
                tmp.replace(path)
                print(name,seed,flush=True)
    audit(fusion=True,write=not audit_only)


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    mode=arg.add_mutually_exclusive_group()
    mode.add_argument('--audit',action='store_true',help='Check main and fusion archives without writing.')
    mode.add_argument('--summarize',action='store_true',help='Rebuild both fusion CSVs from complete archives.')
    mode.add_argument('--resume',action='store_true')
    a=arg.parse_args()
    with threadpool_limits(1):
        run(a.audit,a.resume,a.summarize)
