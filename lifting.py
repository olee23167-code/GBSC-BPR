"""Compare one-step residual coefficients, fixed diffusion and dispersion stopping.

Use two of five disjoint training blocks for global setting selection. The three
remaining blocks are evaluated without choosing a new value. No labels enter fit.
"""
import argparse
import numpy as np
from scipy.sparse import csr_matrix, diags
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import adaptive as ad

OUT = ad.ROOT/'results'/'lifting'
N = 10_000
SEED = 20261224
MAX_DEPTH = 48
ONE = (.5,.75,.9,1.,1.05,1.1,1.2,1.35,1.5)
RATES = (.0625,.125,.25,1/3,.5,2/3,.75)
TARGETS = (.5,.375,.25,.125,.0625)
# 1.0 at depth 1 and rate 1.0 at depth 48 are already in the depth sweep.
DEPTHS = tuple(f'D{i}' for i in range(1,MAX_DEPTH+1))
STEPS = {('D1' if a==1 else f'A{a:g}'):a for a in ONE}
RELAX = {f'R{j}':a for j,a in enumerate(RATES)}
RULES = {f'E{t:g}':t for t in TARGETS}
ARMS = ('Adaptive',*[m for m in STEPS if m!='D1'],*DEPTHS,*RELAX)


def block_indices(name,block):
    cifar = name.startswith('CIFAR')
    order = np.random.default_rng(SEED).permutation(50000 if cifar else 60000)
    return np.sort(order[block*N:(block+1)*N])


def read_block(name,block):
    ix = block_indices(name,block)
    folder = ad.ROOT/'datasets'/('CIFAR-10' if name.startswith('CIFAR') else name)
    if name.startswith('CIFAR'):
        y = np.load(folder/'labels.npy')[ix]
        images = np.load(folder/'images.npy',mmap_mode='r')
    else:
        y = ad.bm.read_idx(folder/'train-labels-idx1-ubyte.gz',1)[ix]
        images = ad.bm.read_idx(folder/'train-images-idx3-ubyte.gz',3)
    if name=='CIFAR-ResNet18':
        with np.load(OUT/'cifar_resnet18.npz') as z:
            np.testing.assert_array_equal(z['indices'],np.arange(50000))
            vec = z['features'][ix]
        x = PCA(n_components=40,svd_solver='randomized',random_state=block).fit_transform(vec)
        x = np.ascontiguousarray(x,dtype=np.float32)
    else:
        x = ad.scale.features(images,ix,block)
    return x,y,ix


def prepare(x,seed):
    owner,leaves = ad.bm.partition_membership(x,8)
    nn,w = ad.scale.neighbor_weights(x,64)
    a,proj,d,c,_,sq = ad.base.cross_projection(owner,nn,w,len(leaves),weight_moment=True)
    v,f = ad.base.eigensolve(a,True,seed)
    b,r,h,l,u = ad.statistics(owner,v*f[:,None],proj,d,c,sq)
    lam = ad.gate(.5*(h[owner]+l),u)
    ii = np.repeat(np.arange(len(nn)),nn.shape[1])
    raw = csr_matrix((w.ravel().astype(float),(ii,nn.ravel())),shape=(len(nn),len(nn)))
    W = raw.maximum(raw.T)
    np.testing.assert_allclose(W.sum(1).A1,d,rtol=1e-10)
    P = (diags(1/d)@W).tocsr()
    np.testing.assert_allclose(P@b,b+r,rtol=1e-10,atol=1e-12)
    return b,r,lam,P,d/d.sum()


def trajectory(state,limit=MAX_DEPTH):
    b,r,_,P,pi = state
    mu = pi@b
    z = b+r
    initial = float(pi@ad.norm2(z-mu))
    prior = 1.
    for step in range(1,limit+1):
        if step!=1:
            z = P@z
        ratio = float(pi@ad.norm2(z-mu))/initial if initial>0 else 0.
        if ratio>prior+1e-10:
            raise ArithmeticError('Centered dispersion increased')
        yield step,z,ratio
        prior = ratio


def choose_depth(ratios,target):
    steps = np.flatnonzero(np.asarray(ratios)<=target)
    return int(steps[0]+1) if steps.size else len(ratios)


def embedding(state,method):
    b,r,lam,P,_ = state
    if method=='Adaptive':
        return b+lam[:,None]*r,1
    if method in STEPS:
        return b+STEPS[method]*r,1
    if method in RELAX:
        z = b.copy()
        for _ in range(MAX_DEPTH):
            z += RELAX[method]*(P@z-z)
        return z,MAX_DEPTH
    if method not in RULES and method not in DEPTHS:
        raise ValueError(method)
    for step,z,ratio in trajectory(state):
        if method==f'D{step}' or ratio<=RULES.get(method,-1):
            break
    return z,step


def fit_predict(x,method,seed=0):
    """Input feature matrix (PCA or full dimensional). Return labels and the number of propagation steps."""
    with threadpool_limits(1):
        state = prepare(np.ascontiguousarray(x,dtype=np.float32),seed)
        z,t = embedding(state,method)
        return ad.bm.kmeans(ad.scale.normalize(z),10,seed),t


def archive(name,block):
    return OUT/f'block{block}_{name}.npz'


def sweep(name,block):
    x,y,ix = read_block(name,block)
    state = prepare(x,block)
    def classify(z):
        return ad.bm.kmeans(ad.scale.normalize(z),10,block).astype(np.uint8)
    out = dict(indices=ix,y=y,old_weight=state[2])
    ratios = []
    for step,z,ratio in trajectory(state):
        out[f'D{step}'] = classify(z)
        ratios.append(ratio)
    for method in ARMS:
        if method not in DEPTHS:
            out[method] = classify(embedding(state,method)[0])
    out['ratios'] = np.array(ratios)
    filename = archive(name,block)
    tmp = filename.with_suffix('.part.npz')
    np.savez_compressed(tmp,**out)
    tmp.replace(filename)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--blocks',nargs='+',type=int,choices=range(5),default=range(5))
    cli.add_argument('--resume',action='store_true')
    args=cli.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(1):
        for block in args.blocks:
            for dataset in ad.TEST:
                if args.resume and archive(dataset,block).exists():
                    continue
                sweep(dataset,block)
                print('completed',dataset,block,flush=True)
