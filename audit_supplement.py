"""Recompute all added scores and validate schedule, partitions and tables."""
import csv
import json
import itertools
from statistics import mean,stdev,median
import numpy as np
from sklearn.metrics import adjusted_rand_score
from sc_fagc import OUT, ROOT, save_csv, segment, score, K_GRID
from feature_compare import METHODS, FEATURES, SEEDS
from repeat_timing import METHODS as FIXED
from scale60 import SETS
from cifar_car_clusters import get_groups, matched


def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def validate_metrics():
    stats={}
    _,sy=segment()
    yy=np.load(ROOT/'datasets/CIFAR-10/labels.npy')
    for group,truth,c in [('segment',sy,7), ('feature',yy[50000:],10)]:
        rows=read(group+'_runs')
        metrics=('ari','nmi','acc')
        checks=[]
        pairs=set()
        summaries=[]
        with np.load(OUT/(group+'_labels.npz')) as data:
            np.testing.assert_array_equal(truth,data['y'])
            if group=='feature':
                np.testing.assert_array_equal(data['indices'],np.arange(50000,60000))
            for row in rows:
                s=int(row['seed'])
                if group=='feature':
                    f,m=row['feature'],row['method']
                    key=f'{f}_{s}_{m}'
                    case=(f,m,s)
                    if m=='BPR-NC':
                        actual=adjusted_rand_score(data[f'{f}_{s}_NC-Soft'], data[key])
                        assert abs(actual-float(row['agreement']))<1e-12
                        checks.append(actual)
                else:
                    k=int(row['k'])
                    key=f's{s}_k{k}'
                    case=k,s
                assert case not in pairs
                pairs.add(case)
                assert data[key].shape==truth.shape
                derived=score(truth,data[key],c)
                for q in metrics:
                    assert abs(float(row[q])-derived[q]) < 1e-11
                if row['mass_min']:
                    assert float(row['mass_min'])>=int(row['alpha'])-1e-5
                    assert float(row['mass_max'])<=int(row['beta'])+1e-5
                    assert float(row['row_error'])<1e-9
        if group=='feature':
            assert pairs==set(itertools.product(FEATURES,METHODS,SEEDS))
            keys=('feature','method')
            stats['feature_min_agreement']=min(checks)
        else:
            assert pairs==set(itertools.product(K_GRID,range(10)))
            keys=('k',)
        for identity in dict.fromkeys(tuple(row[j] for j in keys) for row in rows):
            sub=[r for r in rows if tuple(r[j] for j in keys)==identity]
            summary=dict(zip(keys,identity))
            summary['runs']=len(sub)
            for q in metrics:
                vals=[float(r[q]) for r in sub]
                summary[q+'_mean']=mean(vals)
                summary[q+'_sd']=stdev(vals)
            summaries.append(summary)
        stats[group+'_runs']=len(pairs)
        save_csv(OUT/(group+'_summary.csv'),summaries)
    cars=[get_groups(ROOT,yy,i)[1] for i in (0,1)]
    images=np.load(ROOT/'datasets/CIFAR-10/images.npy',mmap_mode='r')
    stats['cars_in_matched_cluster']=[len(g) for g in cars]
    stats['cars_intersection']=len(np.intersect1d(*cars))
    stats['cars_mean_rgb']=[float(images[g].mean()) for g in cars]
    raw=[np.load(ROOT/'results'/'boundary60_labels'/f'CIFAR-10_{i}_BPR-NC.npy')
         for i in (0,1)]
    stats['across_seed_ari']=adjusted_rand_score(*raw)
    stats['feature_class_counts']={}
    stats['matched_by_class']={}
    counts=[]
    with np.load(OUT/'feature_labels.npz') as data:
        y=data['y']
        for f in FEATURES:
            totals=[]
            for seed in SEEDS:
                labels=matched(y,data[f'{f}_{seed}_BPR-NC'])
                diag=np.bincount(y[labels==y],minlength=10)
                totals.append(diag)
                for cls,(num,den) in enumerate(zip(diag,np.bincount(y))):
                    counts.append(dict(feature=f,seed=seed,category=cls,matched=num,
                                       support=den,rate=num/den))
            stats['feature_class_counts'][f]=totals[0].tolist()
            stats['matched_by_class'][f]=np.array(totals).tolist()
    save_csv(OUT/'matched_by_class.csv',counts)
    return stats


def validate_times():
    records=[]
    for mode,ds in [('fixed',SETS),('full',('MNIST','CIFAR-10'))]:
        for d in ds:
            rows=read(f'timing_{mode}_{d}')
            methods=FIXED if mode=='fixed' else (FIXED[0],FIXED[2])
            assert len(rows)==7*len(methods)
            good=[]
            for j in range(7):
                runs=[r for r in rows if int(r['round'])==j]
                order=tuple(r['method'] for r in runs)
                expected=(list(itertools.permutations(methods))[j-1] if j and mode=='fixed'
                          else methods[::-1] if j and j%2==0 else methods)
                assert order==expected
                for row in runs:
                    assert int(row['seed'])==0 and int(row['n'])==60000
                    phases=sum(float(row[k]) for k in row if k.endswith('_s') and k!='total_s')
                    assert 0<phases<float(row['total_s'])+1e-6
                    if j:
                        good.append(row)
            for m in methods:
                runs=[r for r in good if r['method']==m]
                summary=dict(mode=mode,dataset=d,method=m,runs=len(runs))
                for k in ('load_s','feature_s','partition_s','graph_s','eigen_s','lift_s','kmeans_s','spectral_s','assign_s','total_s','stored_nnz'):
                    summary[k+'_median']=median(float(r[k]) for r in runs) if k in runs[0] else ''
                totals=[float(r['total_s']) for r in runs]
                summary.update(min_s=min(totals),max_s=max(totals),sd_s=stdev(totals),
                               min_agreement=min(float(r['agreement']) for r in runs))
                records.append(summary)
    save_csv(OUT/'timing_summary.csv',records)
    return dict(timed=sum(r['runs'] for r in records),warmups=len(records),
                timing_min_agreement=min(r['min_agreement'] for r in records))


if __name__=='__main__':
    report={**validate_metrics(),**validate_times()}
    (OUT/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(report)
