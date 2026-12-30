"""Single-thread paired timing with a shared neighbour list and full-pipeline checks."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, csv, gc, json, platform, sys, itertools
from time import perf_counter as clock
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics import adjusted_rand_score as ari
from threadpoolctl import threadpool_limits
import benchmark as bm
import boundary60 as b
import scale60 as s

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "supplement"
METHODS = ("NC-Sparse", "WZ", "BPR-NC")
def stage(owner, nn, w, method):
    n, m = len(owner), int(owner.max()+1)
    t0 = clock()
    if method=="BPR-NC":
        a, lift, degree, cross, edges = b.cross_projection(owner, nn, w, m)
    else:
        ix = np.arange(n)
        directed = csr_matrix((w.ravel(), (np.repeat(ix, nn.shape[1]),nn.ravel())),shape=(n,n))
        graph=directed.maximum(directed.T)
        z=csr_matrix((np.ones(n),(ix,owner)),shape=(n,m))
        degree=np.asarray(graph.sum(axis=1)).ravel()
        if method=="WZ":
            lift=(graph @ z).tocsr()
            a=(z.T @ lift).tocsr()
        else:
            lift=graph
            a=(z.T @ graph @ z).tocsr()
    t1=clock()
    u,sc=b.eigensolve(a,True,0)
    t2=clock()
    v=u*sc[:,None]
    h=v[owner]
    if method=="BPR-NC":
        correction=lift@v
        correction-=cross[:,None]*h
        h+=(.5/degree)[:,None]*correction
    else:
        h=.5*h+.5*(lift@(v if method=="WZ" else h))/degree[:,None]
    h=s.normalize(h)
    t3=clock()
    labels=bm.kmeans(h,10,0)
    t4=clock()
    return labels, dict(graph_s=t1-t0,eigen_s=t2-t1,lift_s=t3-t2,kmeans_s=t4-t3,total_s=t4-t0,stored_nnz=lift.nnz)

def run(mode,dataset,seed=0):
    ref=np.load(ROOT/'results'/'boundary60_labels'/f'{dataset}_{seed}_NC-Soft.npy')
    if mode=="fixed":
        images,y,idx=s.load_case(dataset,60000,seed)
        x=s.features(images,idx,seed)
        del images
        owner,_=bm.partition_membership(x,8)
        nn,w=s.neighbor_weights(x,64)
        orders=[METHODS]+list(itertools.permutations(METHODS))
    else:
        pair=("NC-Sparse","BPR-NC")
        orders=[pair]+[pair if j%2==0 else pair[::-1] for j in range(6)]
    f=OUT/f'timing_{mode}_{dataset}.csv'
    buf=[]
    for r,order in enumerate(orders):
        for pos,method in enumerate(order):
            gc.collect()
            if mode=="fixed":
                labels,metrics=stage(owner,nn,w,method)
            else:
                metrics={}
                t=clock()
                images,y,idx=s.load_case(dataset,60000,seed)
                metrics['load_s']=clock()-t
                t1=clock()
                x=s.features(images,idx,seed)
                del images
                metrics['feature_s']=clock()-t1
                labels,_,_,_,_,neighbors=b.fit(x,method,seed,metrics)
                metrics['total_s']=clock()-t
                del x,neighbors
            row=dict(dataset=dataset,seed=seed,n=60000,round=r,position=pos+1,method=method,
                     **metrics,ari=ari(y,labels),agreement=ari(ref,labels))
            buf.append(row)
            print(mode,dataset,r,method,round(metrics["total_s"],4),row['agreement'],flush=True)
            with f.with_suffix('.tmp').open('w',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,list(row))
                writer.writeheader()
                writer.writerows(buf)
            f.with_suffix('.tmp').replace(f)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['fixed','full'])
    cli.add_argument('--datasets',nargs='+',choices=s.SETS)
    args=cli.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    import importlib.metadata as md
    (OUT/'timing_environment.json').write_text(json.dumps(dict(python=sys.version,os=platform.platform(),
         threads=1, libs={k:md.version(k) for k in ('numpy','scipy','scikit-learn','usearch','threadpoolctl')}),indent=2),encoding='utf-8')
    with threadpool_limits(1):
        for ds in args.datasets or (s.SETS if args.mode=='fixed' else ('MNIST','CIFAR-10')):
            run(args.mode,ds)
