"""Select global settings on blocks 0 and 1. Audit scores on blocks 2--4 separately."""
import argparse
import json
from statistics import mean, stdev
import numpy as np
from threadpoolctl import threadpool_limits
from audit_adaptive import fast_score
from sc_fagc import save_csv, score
import lifting as lf

OUT = lf.OUT
TEST = lf.ad.TEST
GROUPS = dict(single=list(lf.STEPS),depth=list(lf.DEPTHS),
              rate=[*lf.RELAX,'D48'],stop=list(lf.RULES))
PARTS = {'tune':(0,1),'check':(2,3,4)}


def evaluate(part):
    rows = []
    for name in TEST:
        indices = np.concatenate([lf.block_indices(name,b) for b in range(5)])
        if len(np.unique(indices))!=5*lf.N:
            raise ValueError(f'{name}: 图像块内或块间存在重复索引')
        for block in PARTS[part]:
            with np.load(lf.archive(name,block)) as z:
                y = z['y']
                np.testing.assert_array_equal(z['indices'],lf.block_indices(name,block))
                folder = lf.ad.ROOT/'datasets'/('CIFAR-10' if name.startswith('CIFAR') else name)
                truth = (np.load(folder/'labels.npy') if name.startswith('CIFAR') else
                         lf.ad.bm.read_idx(folder/'train-labels-idx1-ubyte.gz',1))
                np.testing.assert_array_equal(y,truth[z['indices']])
                ratios = z['ratios']
                if not (ratios.shape==(lf.MAX_DEPTH,) and np.isfinite(ratios).all()
                        and np.all(np.diff(ratios)<=1e-10) and ratios.min()>=0
                        and (abs(ratios[0]-1)<1e-10 or not ratios.any())):
                    raise ValueError(f'{name}/{block}: 离差曲线不合法')
                for m in (*lf.ARMS,*lf.RULES):
                    if m in lf.RULES:
                        t = lf.choose_depth(ratios,lf.RULES[m])
                        src = f'D{t}'
                    else:
                        t = int(m[1:]) if m in lf.DEPTHS else lf.MAX_DEPTH if m in lf.RELAX else 1
                        src = m
                    p = z[src]
                    if (p.shape!=y.shape or p.dtype.kind not in 'iu'
                            or not np.array_equal(np.unique(p),np.arange(10))):
                        raise ValueError(f'{name}/{block}/{src}: 分区标签不合法')
                    metrics = fast_score(y,p)
                    if m in ('Adaptive','D1') or m in lf.RULES:
                        sc = score(y,p,10)
                        if not all(abs(metrics[k]-sc[k])<1e-10 for k in metrics):
                            raise ValueError(f'{name}/{block}/{src}: 两种评分实现不一致')
                    alpha = lf.RELAX.get(m,lf.STEPS.get(m,1.))
                    if m=='Adaptive':
                        alpha= float(z['old_weight'].mean())
                    ratio = ratios[t-1] if src in lf.DEPTHS else ''
                    rows.append(dict(split=part,dataset=name,block=block,method=m,source=src,
                                    steps=t,coefficient=alpha,ratio=ratio,**metrics))
    return rows


def summarize(rows):
    table=[]
    for dataset in ('ALL',*TEST):
        for method in (*lf.ARMS,*lf.RULES):
            sub = [r for r in rows if r['method']==method and (dataset=='ALL' or r['dataset']==dataset)]
            table.append(dict(split=sub[0]['split'],dataset=dataset,method=method,n=len(sub),
                              steps=mean(r['steps'] for r in sub),ari=mean(r['ari'] for r in sub),
                              sd=stdev(r['ari'] for r in sub),nmi=mean(r['nmi'] for r in sub),
                              acc=mean(r['acc'] for r in sub)))
    return table


def select(table):
    scores = {r['method']:r['ari'] for r in table if r['dataset']=='ALL'}
    settings = {key:max(names,key=scores.get) for key,names in GROUPS.items()}
    settings['fixed'] = max([settings[k] for k in ('single','depth','rate')],key=scores.get)
    return settings


def selection():
    return json.loads((OUT/'selection.json').read_text(encoding='utf8'))


def paired_rows(check,params):
    pairing = []
    for block in PARTS['check']:
        by = {(r['dataset'],r['method']):r for r in check if r['block']==block}
        for name in TEST:
            candidate = by[name,params['stop']]
            fixed = by[name,params['fixed']]
            same_steps = [by[name,by[ds,params['stop']]['source']]['ari'] for ds in TEST]
            pairing.append(dict(dataset=name,block=block,steps=candidate['steps'],
                        fixed=fixed['ari'],adaptive=candidate['ari'],
                        delta=candidate['ari']-fixed['ari'],permuted=mean(same_steps)))
    return pairing


def run(part):
    rows = evaluate('tune')
    table = summarize(rows)
    params = select(table)
    print('Validation selection',params)
    if part=='tune':
        (OUT/'selection.json').write_text(json.dumps(params,indent=2),encoding='utf8')
        save_csv(OUT/'tuning.csv',table)
        for row in table:
            if row['dataset']=='ALL' and row['method'] in set(params.values())|set(lf.RULES)|set(lf.STEPS):
                print(row['method'],round(row['ari'],6),round(row['steps'],2))
        return
    if params!=selection():
        raise ValueError('Validation selection differs from the frozen choice.')
    check = evaluate('check')
    scores = summarize(check)
    save_csv(OUT/'runs.csv',rows+check)
    save_csv(OUT/'summary.csv',table+scores)
    pairing = paired_rows(check,params)
    save_csv(OUT/'paired.csv',pairing)
    print('Check stopped vs. fixed',mean(r['delta'] for r in pairing),
          'wins',sum(r['delta']>1e-12 for r in pairing))
    print('Mean ARI under all equal-budget step permutations',mean(r['permuted'] for r in pairing))
    for method in dict.fromkeys(['Adaptive','A0.5','D1',*params.values()]):
        sub=[r for r in scores if r['method']==method]
        print(method,'ARI',np.round([r['ari'] for r in sub],5),'T',np.round([r['steps'] for r in sub],2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('part',choices=PARTS)
    with threadpool_limits(1):
        run(cli.parse_args().part)
