"""Independent implementation of Liu, SC-FAGC, ICML 2026.
https://proceedings.mlr.press/v306/jiachen26a.html
N2HI follows Nie et al. (2024), Eqs. 21-24 and the pairwise refinement rule.
BKHK split initialization, tie breaking and numerical tolerances are local choices.
"""
from pathlib import Path
import hashlib
import zipfile
import csv
from itertools import product
import numpy as np
from scipy.optimize import minimize, linear_sum_assignment
from scipy.special import softmax, xlogy
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'/'supplement'
K_GRID = tuple(range(5,41,5))


def bkhk(x, seed, m=1024):
    """Balanced recursive two-means. At fixed centers sorting the distance
    differences gives the minimum-cost assignment with prescribed group sizes."""
    if not (1 < m <= len(x)) or m & (m-1):
        raise ValueError('m must be a power of two no greater than n')
    rng = np.random.default_rng(seed)
    groups = [np.arange(len(x))]
    while len(groups)<m:
        children = []
        for ids in groups:
            points = x[ids]
            a = points[rng.integers(len(ids))]
            b = points[np.sum((points-a)**2,axis=1).argmax()]
            mid = len(ids)//2
            prev = None
            for _ in range(20):
                # Sort squared distance to a minus squared distance to b.
                order = np.argsort(points @ (b-a),kind='stable')
                left, right = np.sort(order[:mid]), np.sort(order[mid:])
                if np.array_equal(prev,left):
                    break
                prev = left
                a, b = points[left].mean(0), points[right].mean(0)
            children.extend((ids[left],ids[right]))
        groups = children
    return np.asarray([x[g].mean(0) for g in groups])


def nearest(x, seed, kmax, m=1024):
    centers = bkhk(x, seed, m)
    nn, ds = [], []
    for i in range(0,len(x),1024):
        d = cdist(x[i:i+1024], centers, 'sqeuclidean')
        order = np.argsort(d,axis=1,kind='stable')[:,:kmax+1]
        nn.append(order)
        ds.append(np.take_along_axis(d,order,axis=1))
    return np.vstack(nn), np.vstack(ds)


def bipartite(nn, ds, k, m=1024):
    # Eq. 3. If every distance ties, use equal neighbor probabilities.
    w = np.maximum(ds[:,k,None]-ds[:,:k],0.)
    totals = w.sum(1,keepdims=True)
    w = np.divide(w,totals,out=np.full_like(w,1/k),where=totals>0)
    b = csr_matrix((w.ravel(),(np.repeat(np.arange(len(ds)),k),nn[:,:k].ravel())),
                   shape=(len(ds),m))
    b.eliminate_zeros()
    np.testing.assert_allclose(np.asarray(b.sum(1)),1.,rtol=1e-11,atol=1e-12)
    return b


def n2hi(gram,c):
    g = gram.toarray()
    labels = np.arange(len(g))
    while len(g)>c:
        fresh = g.copy()
        np.fill_diagonal(fresh,-np.inf)
        idx = np.arange(len(g))
        links = csr_matrix((np.ones(len(g)), (idx,fresh.argmax(1))),shape=g.shape)
        count,owner = connected_components(links,directed=False)
        if count < c:
            break
        mean_map = csr_matrix((1/np.bincount(owner)[owner], (idx,owner)),shape=(len(g),count))
        labels = owner[labels]
        g = (mean_map.T @ g) @ mean_map
    while len(g)>c:
        np.fill_diagonal(g,-np.inf)
        a,b = sorted(np.unravel_index(g.argmax(),g.shape))
        g[a,:] = g[:,a] = (g[a,:]+g[b,:])/2
        g = np.delete(np.delete(g,b,0),b,1)
        labels[labels==b]=a
        labels[labels>b]-=1
    return np.eye(c)[labels]


def transport(score, low, high, eps=.01):
    # The row-normalized Gibbs kernel is insensitive to row shifts.
    score = score-score.max(1,keepdims=True)
    c = score.shape[1]
    p = softmax(score/eps,axis=1)
    if p.sum(0).min() >= low and p.sum(0).max() <= high:
        return p
    # Warm-start the two column potentials by minimizing the smooth
    # convex dual after row normalization. This prevents overflow and
    # very slow scaling for epsilon=0.01 and almost discrete assignments.
    def dual(z):
        t = (score + z[:c] - z[c:])/eps
        mx = t.max(1,keepdims=True)
        u = np.exp(t-mx)
        den = u.sum(1,keepdims=True)
        mass = (u/den).sum(0)
        value = eps*(mx+np.log(den)).sum() - low*z[:c].sum()+high*z[c:].sum()
        return value,np.r_[mass-low,high-mass]
    sol = minimize(dual,np.zeros(2*c),jac=True,method='L-BFGS-B',bounds=[(0,None)]*(2*c),
                   options=dict(ftol=1e-15,gtol=1e-9,maxiter=600,maxls=60))
    q,v = sol.x[:c]/eps,-sol.x[c:]/eps
    logp = score/eps
    for _ in range(3000):
        # Liu, Algorithm 1, steps 11-14 in log coordinates. u is implicit.
        p = softmax(logp+q+v,axis=1)
        mass = np.maximum(p.sum(0),1e-240)
        dq = np.maximum(q+np.log(low/mass),0)-q
        dv = np.minimum(v+np.log(high/mass)-dq,0)-v
        if max(abs(dq).max(),abs(dv).max()) < 1e-8:
            break
        q,v = q+dq,v+dv
    else:
        raise RuntimeError('Transport did not converge')
    mass = p.sum(0)
    if mass.min()<low-1e-5 or mass.max()>high+1e-5:
        raise RuntimeError('Anchor bound violation')
    return p


def fit(b,c,eps=.01):
    gram = (b.T@b).tocsr()
    m = gram.shape[0]
    low,high = int(np.floor(.4*m/c)),int(np.ceil(2.*m/c))
    u = n2hi(gram,c)
    prev = None
    for step in range(1,201):
        u = transport(2*(gram@u),low,high,eps)
        j = np.sum(u*(gram@u))-eps*xlogy(u,u).sum()
        if prev is not None:
            if j < prev-1e-5:
                raise RuntimeError('Nonmonotonic feasible step')
            if abs(j-prev)<=1e-8*max(1,abs(prev)):
                break
        prev=j
    else:
        raise RuntimeError('SC-FAGC outer loop did not converge')
    col = u.sum(0)
    audit = dict(steps=step,objective=float(j),alpha=low,beta=high,
                 mass_min=float(col.min()),mass_max=float(col.max()),
                 row_error=float(abs(u.sum(1)-1).max()))
    return np.asarray(b@u).argmax(1),audit


def score(y,pred,c):
    tab = np.zeros((c,c),dtype=int)
    np.add.at(tab,(y,pred),1)
    r,k=linear_sum_assignment(-tab)
    return dict(ari=adjusted_rand_score(y,pred), nmi=normalized_mutual_info_score(y,pred),
                acc=tab[r,k].sum()/len(y))


def segment():
    path=ROOT/'datasets'/'image_segmentation.zip'
    if hashlib.sha256(path.read_bytes()).hexdigest()!='db4297f9a7d6acfe63495452118bdeff9c0d0eab14c75bd0ee7678f79f488914':
        raise ValueError('Check UCI file from https://archive.ics.uci.edu/static/public/50/image+segmentation.zip')
    data=[]
    with zipfile.ZipFile(path) as z:
        for name in ('segmentation.data','segmentation.test'):
            data.extend(list(csv.reader(z.read(name).decode('ascii').splitlines()[5:])))
    x=np.array([r[1:] for r in data],float)
    y=np.unique([r[0] for r in data],return_inverse=True)[1]
    assert x.shape==(2310,19) and np.all(np.bincount(y)==330)
    return StandardScaler().fit_transform(x),y


def save_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def experiment():
    OUT.mkdir(parents=True,exist_ok=True)
    x,y=segment()
    rows=[]
    predstore=dict(y=y)
    for seed in range(10):
        nn,ds=nearest(x,seed,max(K_GRID))
        for k in K_GRID:
            labels,detail=fit(bipartite(nn,ds,k),7)
            predstore[f's{seed}_k{k}']=labels.astype(np.uint8)
            row=dict(dataset='Segment',n=len(y),seed=seed,anchors=1024,k=k,
                     **score(y,labels,7),**detail)
            rows.append(row)
            print(seed,k,round(row['acc'],4),detail['steps'],flush=True)
        save_csv(OUT/'segment_runs.csv',rows)
        np.savez_compressed(OUT/'segment_labels.npz',**predstore)
    assert len(rows)==80


if __name__=='__main__':
    with threadpool_limits(limits=1):
        experiment()
