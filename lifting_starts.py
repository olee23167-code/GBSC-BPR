"""Verify the validation choices using the same ten initial image sets."""
import argparse
import csv
from statistics import mean
import numpy as np
from sklearn.cluster import KMeans, kmeans_plusplus
from threadpoolctl import threadpool_limits
import lifting as lf
from audit_lifting import selection, PARTS, OUT, TEST, fast_score, save_csv

REPEATS = 10


def methods():
    frozen = selection()
    with (OUT/'tuning.csv').open(encoding='utf8') as fp:
        row = next(r for r in csv.DictReader(fp) if r['dataset']=='ALL' and r['method']==frozen['stop'])
    matched = 'D'+str(round(float(row['steps'])))
    return list(dict.fromkeys(['Adaptive','D1',*frozen.values(),matched,'LocalFixed']))


def local_fixed(name):
    # Supplementary control chosen from the tuning scores only, once per group.
    with (OUT/'tuning.csv').open(encoding='utf8') as fp:
        rows=[r for r in csv.DictReader(fp) if r['dataset']==name and r['method'] in lf.DEPTHS]
    return max(rows,key=lambda r:float(r['ari']))['method']


def path(name,block):
    return OUT / f'common{block}_{name}.npz'


def fit(name,block,arms):
    x,_,ix = lf.read_block(name,block)
    state = lf.prepare(x,block)
    init = np.stack([kmeans_plusplus(x,10,random_state=193000+10*block+j)[1]
                     for j in range(REPEATS)])
    out = dict(init=init,indices=ix)
    for m in arms:
        z,steps = lf.embedding(state,local_fixed(name) if m=="LocalFixed" else m)
        z = lf.ad.scale.normalize(z)
        out[m] = np.stack([KMeans(10,init=z[idx].copy(),n_init=1,random_state=0,
                         algorithm='lloyd').fit_predict(z).astype(np.uint8) for idx in init])
        out[m+'_steps'] = steps
    tmp = path(name,block).with_suffix('.part.npz')
    np.savez_compressed(tmp,**out)
    tmp.replace(path(name,block))


def audit(arms, *, write=False):
    from transfer import compare_csv, partition, step_count
    rows = []
    for name in TEST:
        for block in PARTS['check']:
            with np.load(path(name,block)) as z, np.load(lf.archive(name,block)) as source:
                np.testing.assert_array_equal(z['indices'],source['indices'])
                init=z['init']
                if (init.shape!=(REPEATS,10) or init.dtype.kind not in 'iu'
                        or init.min()<0 or init.max()>=lf.N or any(len(set(a))!=10 for a in init)):
                    raise ValueError(f'{name}/{block}: 初始图像索引不合法')
                for m in arms:
                    steps=step_count(z[m+'_steps'],path(name,block))
                    if m=='LocalFixed':
                        expected=int(local_fixed(name)[1:])
                    elif m in lf.RULES:
                        expected=lf.choose_depth(source['ratios'],lf.RULES[m])
                    elif m in lf.RELAX:
                        expected=lf.MAX_DEPTH
                    else:
                        expected=int(m[1:]) if m in lf.DEPTHS else 1
                    labels=z[m]
                    if steps!=expected or labels.shape!=(REPEATS,lf.N):
                        raise ValueError(f'{name}/{block}/{m}: 步数或分区形状不符')
                    for j,p in enumerate(labels):
                        partition(p,lf.N,(name,block,m,j))
                        rows.append(dict(dataset=name,block=block,start=j,method=m,
                                    steps=steps,**fast_score(source['y'],p)))
    result = []
    stop = selection()['stop']
    for name in ('ALL',*TEST):
        sub = [r for r in rows if name=='ALL' or r['dataset']==name]
        for m in arms:
            current = [r for r in sub if r['method']==m]
            delta = [s['ari']-r['ari'] for s,r in zip([a for a in sub if a['method']==stop],current)]
            result.append(dict(dataset=name,method=m,n=len(current),ari=mean(r['ari'] for r in current),
                       nmi=mean(r['nmi'] for r in current),acc=mean(r['acc'] for r in current),
                       stop_minus_current=mean(delta),stop_wins=sum(v>1e-12 for v in delta),
                       ties=sum(abs(v)<=1e-12 for v in delta)))
    with (OUT/'summary.csv').open(encoding='utf8') as fp:
        table={(r['dataset'],r['method']):r for r in csv.DictReader(fp) if r['split']=='check'}
    local=[]
    for name in TEST:
        arm=local_fixed(name)
        local.append(dict(dataset=name,steps=int(arm[1:]),
                     **{k:table[name,arm][k] for k in ('ari','nmi','acc')}))
    for filename,expected,keys in [
            ('common_runs.csv',rows,('dataset','block','start','method')),
            ('common_summary.csv',result,('dataset','method')),
            ('local_fixed.csv',local,('dataset',))]:
        if write:
            save_csv(OUT/filename,expected)
        else:
            compare_csv(OUT/filename,expected,keys)
    print(f'共同起点 {len(rows)} 条，汇总 {len(result)} 条，分组固定 {len(local)} 条')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--audit',action='store_true',help='Check archived NPZ and CSV files without writing.')
    mode.add_argument('--summarize',action='store_true',help='Regenerate the three CSVs from archived labels.')
    mode.add_argument('--resume',action='store_true')
    args = cli.parse_args()
    arms = methods()
    with threadpool_limits(1):
        if not (args.audit or args.summarize):
            for b in PARTS['check']:
                for d in TEST:
                    if not args.resume or not path(d,b).exists():
                        fit(d,b,arms)
                        print('completed',d,b,flush=True)
        audit(arms,write=not args.audit)
