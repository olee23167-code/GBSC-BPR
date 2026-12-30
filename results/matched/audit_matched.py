"""Read-only audit of the matched controls, including the saved tuning grid."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
if __name__=='__main__':
    sys.path.insert(0,str(ROOT))
from audit_adaptive import fast_score
from transfer import check_indices, compare_csv, lf, partition, step_count

GROUPS={'CIFAR-10':'RGB-gradient','CIFAR-ResNet18':'ResNet18'}
METHODS=('E0.375','D12','SC-FAGC','kNN-SC','GB-Anchor','KMeans','BPR-NC','SC-FAGC-tuned')
SPLITS={'test':(GROUPS,range(5)),'check':(lf.ad.TEST,range(2,5))}


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def load(split,name,seed):
    path=HERE/f'{split}_{name}_{seed}.npz'
    origin=ROOT/'results/supplement/feature_labels.npz' if split=='test' else lf.archive(name,seed)
    with np.load(path) as z, np.load(origin) as ref:
        check_indices(z['indices'],ref['indices'],path)
        y=partition(z['y'],10000,path)
        if not np.array_equal(ref['y'],y):
            raise ValueError(f'{path}: 标签顺序错误')
        if split=='check':
            t=lf.choose_depth(ref['ratios'],.375)
            if t!=step_count(z['steps'],path):
                raise ValueError(f'{path}: 停止步数与保存的离差曲线不符')
            for key,source in [('E0.375',f'D{t}'),('D12','D12'),('BPR-NC','A0.5')]:
                if not np.array_equal(z[key],ref[source]):
                    raise ValueError(f'{path}: {key} 与原分区不符')
        return {k:z[k] for k in z.files}


def audit():
    grid=[]
    for name in lf.ad.TEST:
        for seed in (0,1):
            z=load('tune',name,seed)
            for k in range(5,41,5):
                pred=partition(z[f'k{k}'],10000,(name,seed,k))
                grid.append(dict(dataset=name,seed=seed,k=k,**fast_score(z['y'],pred)))
    compare_csv(HERE/'sc_tuning.csv',grid,('dataset','seed','k'))
    selected=json.loads((HERE/'sc_selection.json').read_text('utf8'))
    scores={k:mean(r['ari'] for r in grid if r['k']==k) for k in range(5,41,5)}
    k=max(scores,key=scores.get)
    if selected['k']!=k or any(not abs(selected['mean_ari'][str(i)]-v)<1e-10 for i,v in scores.items()):
        raise ValueError('sc_selection.json 与调参网格不符')
    stored={(r['feature'],int(r['seed']),r['method']):r
            for r in read(ROOT/'results/supplement/feature_runs.csv')}
    base={(r['dataset'],int(r['block']),r['method']):r
          for r in read(lf.OUT/'runs.csv') if r['split']=='check'}
    rows=[]
    summary=[]
    for split,(names,seeds) in SPLITS.items():
        for name in names:
            for seed in seeds:
                z=load(split,name,seed)
                steps={'E0.375':step_count(z['steps'],(name,seed)),'D12':12,'BPR-NC':1}
                for m in METHODS:
                    if m=='SC-FAGC-tuned' and k!=10:
                        with np.load(HERE/f'tuned_k{k}_{split}_{name}_{seed}.npz') as tuned:
                            pred=tuned['labels']
                    else:
                        pred=z['SC-FAGC' if m=='SC-FAGC-tuned' else m]
                    pred=partition(pred,10000,(split,name,seed,m))
                    metrics=fast_score(z['y'],pred)
                    ref=None
                    if split=='test' and m in ('BPR-NC','KMeans','kNN-SC','GB-Anchor','SC-FAGC'):
                        ref=stored[GROUPS[name],seed,m]
                    elif split=='check' and m in steps:
                        ref=base[name,seed,'A0.5' if m=='BPR-NC' else m]
                    if ref and any(not abs(float(ref[key])-v)<1e-10 for key,v in metrics.items()):
                        raise ValueError(f'{split}/{name}/{seed}/{m}: 与参照实验的分数不符')
                    rows.append(dict(split=split,dataset=name,seed=seed,method=m,
                                     steps=steps.get(m,''),clusters=10,**metrics))
        for name in (*names,'ALL'):
            subset=[r for r in rows if r['split']==split and name in ('ALL',r['dataset'])]
            stop=[r for r in subset if r['method']=='E0.375']
            for m in METHODS:
                group=[r for r in subset if r['method']==m]
                diffs=[a['ari']-b['ari'] for a,b in zip(stop,group,strict=True)]
                item=dict(split=split,dataset=name,method=m,n=len(group))
                for metric in ('ari','nmi','acc'):
                    item[metric]=mean(r[metric] for r in group)
                    item[metric+'_sd']=stdev(r[metric] for r in group)
                item.update(stop_minus_method=mean(diffs),stop_wins=sum(d>1e-12 for d in diffs))
                summary.append(item)
    compare_csv(HERE/'runs.csv',rows,('split','dataset','seed','method'))
    compare_csv(HERE/'summary.csv',summary,('split','dataset','method'))
    print(f'同图对照核验通过  调参 {len(grid)} 条，逐次 {len(rows)} 条，汇总 {len(summary)} 条')
    return rows


if __name__=='__main__':
    audit()
