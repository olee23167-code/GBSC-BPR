"""Audit saved predictions, ablations, weight controls and operator identities.

Rebuild every table without rerunning clustering. The class mixture statistics
are calculated strictly after saving the unsupervised assignments.
"""
from collections import defaultdict
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score as ari
from sc_fagc import score, save_csv
import adaptive as ad
from shared_starts import SHARED, STARTS, path_for

OUT = ad.OUT


def check_operators():
    rng = np.random.default_rng(4)
    max_error = 0.
    for j in range(12):
        n = 48
        owner = np.repeat(np.arange(6),8)
        rows = np.arange(n)
        nn = np.array([rng.choice(rows[rows!=i],5,replace=False) for i in rows])
        if j==0:
            nn = np.stack([(rows//8)*8+(rows+t)%8 for t in range(1,6)],axis=1)
        w = rng.uniform(.01,1.,nn.shape)
        a,pr,d,c,_,w2 = ad.base.cross_projection(owner,nn,w,6,weight_moment=True)
        W = np.zeros((n,n))
        W[rows[:,None],nn] = w
        W = np.maximum(W,W.T)
        v = rng.normal(size=(6,4))
        b,r,h,p,u = ad.statistics(owner,v,pr,d,c,w2)
        P = W/W.sum(1,keepdims=True)
        t = P@v[owner]
        h0 = np.array([np.var(t[owner==k],axis=0).sum() for k in range(len(v))])
        u0 = np.sum(P*np.sum((v[owner][None,:,:]-t[:,None,:])**2,axis=2),axis=1)*np.sum(P**2,axis=1)
        lam = ad.gate(.5*(h[owner]+p),u)
        for actual,expected in [(r,t-b),(h,h0),(u,u0),(p,ad.norm2(t-b)),
                (b+lam[:,None]*r,(1-lam[:,None])*b+lam[:,None]*t)]:
            err = np.abs(actual-expected).max()
            max_error = max(err,max_error)
            assert err<1e-12
        if j==0:
            np.testing.assert_array_equal(b+lam[:,None]*r,b)
    np.testing.assert_array_equal(ad.gate(np.array([0.,2.,0.]),np.array([0.,0.,1.])),[.5,1.,0.])
    return float(max_error)


def truth(suite,name):
    if name.startswith('CIFAR'):
        y = np.load(ad.ROOT/'datasets/CIFAR-10/labels.npy')
        ix = np.arange(50000,60000) if suite=='test' else np.arange(60000)
        return y[ix],ix
    split = 't10k' if suite=='test' else 'train'
    y = ad.bm.read_idx(ad.ROOT/'datasets'/name/(split+'-labels-idx1-ubyte.gz'),1)
    return y,np.arange(len(y))


def diag(y,z,w):
    owner,h = z['owner'],z['H']
    sizes = np.bincount(owner)
    assert sizes.min()>=8
    assert len(h)==len(sizes)
    m = np.bincount(10*owner+y,minlength=10*len(h)).reshape(-1,10)
    impurity = 1.-((m/sizes[:,None])**2).sum(1)
    rho = spearmanr(h,impurity).statistic
    order = np.argsort(h,kind='stable')
    k = len(h)//4
    lam = w['Adaptive']
    np.testing.assert_allclose(lam,z['coefficient'])
    np.testing.assert_allclose(np.sort(lam),np.sort(w['Shuffle']))
    np.testing.assert_array_equal(np.sort(lam),np.sort(w['Within']))
    np.testing.assert_allclose(np.bincount(owner,lam),np.bincount(owner,w['Within']))
    np.testing.assert_allclose(lam.mean(),w['Mean'].mean())
    return dict(balls=len(h),coef_mean=lam.mean(),coef_sd=lam.std(),
                coef_p10=np.percentile(lam,10),coef_p90=np.percentile(lam,90),
                rho=rho,gini_low=impurity[order[:k]].mean(),gini_high=impurity[order[-k:]].mean())


def fast_score(y,p):
    tab = np.bincount(10*y.astype(np.int64)+p,minlength=100).reshape(10,10)
    rows,cols = linear_sum_assignment(-tab)
    n = len(y)
    a,b = tab.sum(1),tab.sum(0)
    def pairs(x):
        return np.sum(x*(x-1))/2
    e = pairs(a)*pairs(b)/(n*(n-1)/2)
    adj = (pairs(tab)-e)/(.5*(pairs(a)+pairs(b))-e)
    def entropy(x):
        z = x[x>0]/n
        return -np.dot(z,np.log(z))
    nmi = 2*(1-entropy(tab)/(entropy(a)+entropy(b)))
    return dict(ari=adj,nmi=nmi,acc=tab[rows,cols].sum()/n)


def summarize(rows,suite,methods):
    result = []
    for dataset in dict.fromkeys(r['dataset'] for r in rows):
        sub = [r for r in rows if r['dataset']==dataset]
        by = defaultdict(dict)
        for row in sub:
            by[row['method']][row['seed'],row['start']] = row
        for method in methods:
            assert set(by[method])==set(by['F50'])
            block = by[method]
            values = dict(suite=suite,dataset=dataset,method=method,runs=len(block))
            for key in ('ari','nmi','acc'):
                a = np.array([r[key] for r in block.values()])
                values[key+'_mean'] = a.mean()
                values[key+'_sd'] = a.std(ddof=1)
            result.append(values)
    return result


def pairs(rows,suite,controls,method='Adaptive'):
    groups = defaultdict(dict)
    for row in rows:
        groups[row['dataset'],row['seed'],row['start']][row['method']] = row
    output = []
    for dataset in dict.fromkeys(r['dataset'] for r in rows):
        for ref in controls:
            paired = [v for (d,s,t),v in groups.items() if d==dataset]
            a = np.array([z[method]['ari']-z[ref]['ari'] for z in paired])
            output.append(dict(suite=suite,dataset=dataset,method=method,reference=ref,runs=len(a),
                    mean=a.mean(),median=np.median(a),sd=a.std(ddof=1),
                    wins=int((a>1e-12).sum()),ties=int((abs(a)<=1e-12).sum()),losses=int((a< -1e-12).sum())))
    return output


def audit():
    check = dict(graphs=12,max_error=check_operators())
    main,shared,summary,paired,diagnostics,agree = [],[],[],[],[],[]
    for suite in ('test','full'):
        rows = []
        for name,seed in ad.cases(suite):
            y,ix = truth(suite,name)
            with np.load(ad.case_path(suite,name,seed)) as z:
                np.testing.assert_array_equal(y,z['y'])
                np.testing.assert_array_equal(ix,z['indices'])
                w = ad.controls(z['owner'],z['H'],z['L'],z['U'],z['cross'],seed)
                diagnostics.append(dict(suite=suite,dataset=name,seed=seed,**diag(y,z,w)))
                if suite=='full':
                    ref = np.load(ad.ROOT/'results/boundary60_labels'/f'{name}_{seed}_BPR-NC.npy')
                    agree.append(ari(ref,z['F50']))
                elif name.startswith('CIFAR'):
                    feature = 'RGB-gradient' if name=='CIFAR-10' else 'ResNet18'
                    with np.load(ad.ROOT/'results/supplement/feature_labels.npz') as ref:
                        agree.append(ari(ref[f'{feature}_{seed}_BPR-NC'],z['F50']))
                for m in ad.METHODS:
                    pred = z[m]
                    assert pred.shape==y.shape and len(np.unique(pred))==10
                    metrics = fast_score(y,pred)
                    other = score(y,pred,10)
                    assert all(abs(v-other[k])<1e-10 for k,v in metrics.items())
                    rows.append(dict(suite=suite,dataset=name,seed=seed,start=-1,method=m,
                            coefficient=w[m].mean(),**metrics))
            if suite=='test':
                with np.load(path_for(name,seed)) as a:
                    assert a['starts'].shape==(STARTS,10)
                    assert all(len(np.unique(j))==10 for j in a['starts'])
                    for m in SHARED:
                        block = a[m]
                        assert block.shape==(STARTS,len(y)) and block.max()<10
                        for j,pred in enumerate(block):
                            shared.append(dict(suite='common',dataset=name,seed=seed,start=j,
                                               method=m,**fast_score(y,pred)))
        main.extend(rows)
        summary.extend(summarize(rows,suite,ad.METHODS))
        paired.extend(pairs(rows,suite,[m for m in ad.METHODS if m!='Adaptive']))
    summary.extend(summarize(shared,'common',SHARED))
    paired.extend(pairs(shared,'common',['F50','F90','F100','Mean','Shuffle','Within','Point','Ball']))
    paired.extend(pairs(shared,'common',['F50','CenteredShuffle'],'Centered'))
    check.update(primary=len(main),common=len(shared),comparisons=len(agree),
                 min_agreement=min(agree),cases=len(diagnostics))
    assert len(main)==528 and len(shared)==2750 and len(agree)==18
    for name,values in [('runs',main),('common_runs',shared),('summary',summary),
                        ('paired',paired),('diagnostics',diagnostics)]:
        save_csv(OUT/(name+'.csv'),values)
    (OUT/'validation.json').write_text(json.dumps(check,indent=2),encoding='utf8')
    print(check)


if __name__=='__main__':
    audit()
