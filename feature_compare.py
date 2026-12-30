"""Matched shallow/deep representations on the entire CIFAR-10 test pool."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
import benchmark
import boundary60
import scale60
import sc_fagc as sc

METHODS = ('KMeans','kNN-SC','NC-Soft','BPR-NC','GB-Anchor','SC-FAGC')
FEATURES = ('RGB-gradient','ResNet18')
SEEDS = range(5)


def compare():
    sc.OUT.mkdir(parents=True,exist_ok=True)
    data = sc.ROOT/'datasets'/'CIFAR-10'
    with np.load(sc.OUT/'cifar_resnet18.npz',allow_pickle=False) as archive:
        indices = archive['indices']
        deep = archive['features']
    assert np.array_equal(indices,np.arange(50000,60000))
    images = np.load(data/'images.npy',mmap_mode='r')
    y = np.load(data/'labels.npy')[indices]
    assert np.all(np.bincount(y)==1000)
    rows=[]
    outputs=dict(y=y,indices=indices)
    for seed in SEEDS:
        for name in FEATURES:
            if name=='RGB-gradient':
                x=scale60.features(images,indices,seed)
            else:
                pca=PCA(n_components=40,svd_solver='randomized',random_state=seed)
                x=np.ascontiguousarray(pca.fit_transform(deep),dtype=np.float32)
            assert x.shape==(10000,40) and np.isfinite(x).all()
            batch={}
            for method in METHODS:
                audit=dict(steps='',objective='',alpha='',beta='',mass_min='',mass_max='',row_error='')
                if method=='KMeans':
                    pred=benchmark.kmeans(x,10,seed)
                elif method=='SC-FAGC':
                    nn,ds=sc.nearest(x.astype(float),seed,kmax=10)
                    pred,audit=sc.fit(sc.bipartite(nn,ds,10),10)
                else:
                    pred=boundary60.fit(x,method,seed,{})[0]
                batch[method]=pred
                outputs[f'{name}_{seed}_{method}']=pred.astype(np.uint8)
                metrics=sc.score(y,pred,10)
                rows.append(dict(feature=name,seed=seed,method=method,n=len(y),**metrics,
                                 agreement=(adjusted_rand_score(batch['NC-Soft'],pred) if method=='BPR-NC' else ''),
                                 **audit))
                print(name,seed,method,round(metrics['ari'],5),flush=True)
            sc.save_csv(sc.OUT/'feature_runs.csv',rows)
            np.savez_compressed(sc.OUT/'feature_labels.npz',**outputs)


if __name__=='__main__':
    with threadpool_limits(1):
        compare()
