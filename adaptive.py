"""Adaptive cross-ball residual lifting and paired ablations on fixed image pools.

No labels enter the graphs, coordinates, coefficients, controls, or K-means.
Run from the project root. See README.md for the experiment design.
"""
import argparse
import json
import platform
import sys
from time import perf_counter
from pathlib import Path
import numpy as np
import scipy
import sklearn
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import benchmark as bm
import boundary60 as base
import scale60 as scale

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'adaptive'
GRAY = ('MNIST','Fashion-MNIST','KMNIST')
TEST = (*GRAY, 'CIFAR-10', 'CIFAR-ResNet18')
FULL = (*GRAY, 'CIFAR-10')
FIXED = {'F0':0.,'F25':.25,'F50':.50,'F75':.75,'F90':.90,'F100':1.}
METHODS = (*FIXED,'Cross','Ball','Point','FlatU','Mean','Shuffle','Within','Adaptive','HalfU','DoubleU')


def cases(suite):
    return [(d,s) for d in (TEST if suite=='test' else FULL)
            for s in range(5 if suite=='test' else 2)]


def read_pool(suite, name, seed):
    if suite=='full':
        images, y, ix = scale.load_case(name,60000,seed)
        x = scale.features(images,ix,seed)
    elif name in GRAY:
        source = ROOT/'datasets'/name
        images = bm.read_idx(source/'t10k-images-idx3-ubyte.gz',3)
        y = bm.read_idx(source/'t10k-labels-idx1-ubyte.gz',1)
        ix = np.arange(10000)
        x = scale.features(images,ix,seed)
    else:
        source = ROOT/'datasets'/'CIFAR-10'
        ix = np.arange(50000,60000)
        y = np.load(source/'labels.npy')[ix]
        if name=='CIFAR-10':
            x = scale.features(np.load(source/'images.npy',mmap_mode='r'),ix,seed)
        else:
            with np.load(ROOT/'results/supplement/cifar_resnet18.npz') as data:
                np.testing.assert_array_equal(data['indices'],ix)
                pca = PCA(n_components=40,svd_solver='randomized',random_state=seed)
                x = np.ascontiguousarray(pca.fit_transform(data['features']),dtype=np.float32)
    assert x.shape==(len(y),40) and np.isfinite(x).all()
    return x,y,ix


def norm2(a):
    return np.einsum('ij,ij->i',a,a)


def statistics(owner, v, projection, degree, cross, moment):
    """Return pre-normalization coordinates, full residual, and label-free statistics.

    The weighted local second moment includes within-ball edges. The noise term
    is a dispersion proxy, not an unbiased variance estimate on this graph.
    """
    if np.any(degree<=0):
        raise ValueError('Isolated point')
    base_coord = v[owner]
    residual = (projection@v - cross[:,None]*base_coord)/degree[:,None]
    target = base_coord + residual
    sizes = np.bincount(owner,minlength=len(v))
    center = np.zeros_like(v)
    np.add.at(center,owner,target)
    center /= sizes[:,None]
    h = np.bincount(owner,norm2(target-center[owner]),minlength=len(v))/sizes
    point = norm2(residual)
    second = (projection@norm2(v)+(degree-cross)*norm2(base_coord))/degree
    local = np.maximum(second-norm2(target),0.)
    u = local*moment/(degree**2)
    return base_coord,residual,h,point,u


def gate(signal,uncertainty):
    den = signal+uncertainty
    return np.divide(signal,den,out=np.full_like(den,.5),where=den>0)


def controls(owner, h, point, u, cross_ratio, seed):
    # Predefined ablations. No per-dataset fit or label-based parameter selection.
    ball = h[owner]
    signal = .5*(ball+point)
    lam = gate(signal,u)
    rng = np.random.default_rng(104729+seed)
    space = np.argsort(owner,kind='stable')
    perm = np.lexsort((rng.random(len(owner)),owner))
    within = np.empty_like(lam)
    within[space] = lam[perm]
    fixed = {name:np.full_like(point,value) for name,value in FIXED.items()}
    weights = dict(**fixed, Cross=np.clip(cross_ratio,0.,1.), Ball=gate(ball,u),
                   Point=gate(point,u), FlatU=gate(signal,u.mean()),
                   Mean=np.full_like(lam,lam.mean()), Shuffle=rng.permutation(lam),
                   Within=within, Adaptive=lam, HalfU=gate(signal,.5*u), DoubleU=gate(signal,2*u))
    assert tuple(weights)==METHODS
    return weights


def prepare(x,seed):
    """All methods in a case share a single partition, graph and eigenspace."""
    owner, leaves = bm.partition_membership(x,8)
    nn, w = scale.neighbor_weights(x,64)
    coarse, projection, degree, cross, _, moment = base.cross_projection(
        owner,nn,w,len(leaves),weight_moment=True)
    vectors, factor = base.eigensolve(coarse,True,seed)
    v = factor[:,None]*vectors
    b,r,h,p,u = statistics(owner,v,projection,degree,cross,moment)
    weights = controls(owner,h,p,u,cross/degree,seed)
    stats = dict(owner=owner.astype(np.int32),H=h,L=p,U=u,cross=cross/degree,
                 coefficient=weights['Adaptive'])
    return b,r,weights,stats


def cluster(b,r,lam,seed):
    if not (np.isfinite(lam).all() and np.all((0<=lam)&(lam<=1))):
        raise ValueError('Invalid coefficient')
    lifted = b.copy()
    lifted += lam[:,None]*r
    return bm.kmeans(scale.normalize(lifted),10,seed).astype(np.uint8)


def fit_predict(x, seed=0, method='Adaptive'):
    """Cluster one unlabeled pool with the paper's ten-cluster protocol.

    x is a 2D floating point image-feature matrix after PCA. Return the
    assignments and the coefficient of each point for the selected method.
    """
    if method not in METHODS:
        raise ValueError(f'Choose one of {METHODS}')
    x = np.ascontiguousarray(x,dtype=np.float32)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError('Expected a finite matrix of image features')
    with threadpool_limits(1):
        b,r,weights,_ = prepare(x,seed)
        lam = weights[method]
        return cluster(b,r,lam,seed),lam


def fit_case(x,seed):
    b,r,weights,stats = prepare(x,seed)
    preds = {}
    for name,lam in weights.items():
        preds[name] = cluster(b,r,lam,seed)
    return preds,weights,stats


def case_path(suite,name,seed):
    return OUT/f'{suite}_{name}_{seed}.npz'


def experiment(suite,resume):
    OUT.mkdir(parents=True,exist_ok=True)
    for name,seed in cases(suite):
        path = case_path(suite,name,seed)
        if resume and path.exists():
            continue
        start = perf_counter()
        x,y,ix = read_pool(suite,name,seed)
        preds,weights,stats = fit_case(x,seed)
        tmp = path.with_suffix('.part.npz')
        np.savez_compressed(tmp,indices=ix,y=y,**stats,**preds)
        tmp.replace(path)
        print(suite,name,seed,len(y),len(preds),'elapsed',round(perf_counter()-start,1),flush=True)
    env = dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,
               sklearn=sklearn.__version__,scipy=scipy.__version__,threads=1,methods=METHODS)
    (OUT/f'{suite}_environment.json').write_text(json.dumps(env,indent=2),encoding='utf8')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('suite',choices=['test','full'])
    cli.add_argument('--resume',action='store_true',help='Use finished case archives from the same design.')
    args = cli.parse_args()
    with threadpool_limits(1):
        experiment(args.suite,args.resume)
