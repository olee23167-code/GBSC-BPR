"""Matched frozen-feature tests. No labels enter feature fitting, graph construction or stopping."""
import argparse
import csv
import math
from sklearn.metrics import adjusted_rand_score
from pathlib import Path
from statistics import mean,stdev
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import lifting as lf
from adaptive import bm,base,scale
import sc_fagc as sc

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'transfer'
METHODS=('E0.375','D12','D1','A0.5','KMeans','kNN-SC','SC-FAGC')
SETS=('Digits','DINO40','DINO384','DINO40L2')


SEEDS=range(5)
ARMS=('UnitKMeans','Fusion1','Fusion12','FusionAuto')
TEST_INDICES=np.arange(50000,60000)


def require_files(paths):
    missing=[str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少必需文件，未更新汇总：\n" + "\n".join(missing))


def check_indices(indices, expected, path):
    if indices.dtype.kind not in 'iu' or not np.array_equal(indices, expected):
        raise ValueError(f"{path}: 样本索引或顺序不一致")


def read_features(path, width):
    with np.load(path, allow_pickle=False) as data:
        check_indices(data['indices'], TEST_INDICES, path)
        x=data['features']
        if x.shape!=(len(TEST_INDICES),width) or x.dtype.kind!='f' or not np.isfinite(x).all():
            raise ValueError(f"{path}: 特征维数、类型或数值错误")
        return x


def partition(labels, n, where):
    if (labels.shape!=(n,) or labels.dtype.kind not in 'iu'
            or not np.array_equal(np.unique(labels),np.arange(10))):
        raise ValueError(f"{where}: 应为 {n} 个整数标签，并包含 0 到 9 的全部类别")
    return labels


def step_count(value, path):
    if value.shape!=() or value.dtype.kind not in 'iu' or not 1<=int(value)<=lf.MAX_DEPTH:
        raise ValueError(f"{path}: steps 应为 1 到 {lf.MAX_DEPTH} 的整数")
    return int(value)


def inputs(name,s):
    if name=='Digits':
        im,y=bm.data(name)
        return np.ascontiguousarray(bm.prepare(im,s,'none',0,False),np.float32),y,np.arange(len(y))
    if name not in SETS:
        raise ValueError(name)
    ix=TEST_INDICES
    x=read_features(OUT/'dino.npz',384)
    y=np.load(ROOT/'datasets/CIFAR-10/labels.npy')[ix]
    if name=='DINO384':
        x=normalize(x)
    else:
        x=PCA(n_components=40,svd_solver='randomized',random_state=s).fit_transform(x)
        if name=='DINO40L2':
            x=normalize(x)
    return np.ascontiguousarray(x,np.float32),y,ix


def run(name,s):
    x,y,ix=inputs(name,s)
    state=lf.prepare(x,s)
    labels={}
    for m in METHODS[:4]:
        z,t=lf.embedding(state,m)
        labels[m]=bm.kmeans(scale.normalize(z),10,s)
        if m=='E0.375':
            step=t
    labels['KMeans']=bm.kmeans(x,10,s)
    labels['kNN-SC']=base.fit(x,'kNN-SC',s,{})[0]
    nn,dist=sc.nearest(x.astype(float),s,10)
    labels['SC-FAGC']=sc.fit(sc.bipartite(nn,dist,10),10)[0]
    tmp=OUT/f'{name}_{s}.part.npz'
    np.savez_compressed(tmp,y=y,indices=ix,steps=step,**{m:r.astype(np.uint8) for m,r in labels.items()})
    tmp.replace(OUT/f'{name}_{s}.npz')
    print(name,s,step,'ACC',*[f'{sc.score(y,labels[m],10)["acc"]:.4f}' for m in METHODS],flush=True)


def compare_csv(path, expected, keys, tol=1e-10):
    """Compare by unique key. File order is immaterial, missing/extra cells are errors."""
    wanted={tuple(str(row[k]) for k in keys):row for row in expected}
    if not expected or len(wanted)!=len(expected):
        raise ValueError(f"{path}: 核验基准为空或有重复键")
    with path.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        if reader.fieldnames!=list(expected[0]):
            raise ValueError(f"{path}: 表头与预期不符")
        for i,row in enumerate(reader,2):
            key=tuple(row[k] for k in keys)
            if None in row or None in row.values() or key not in wanted:
                raise ValueError(f"{path}:{i} 缺列、多列、重复或未知记录 {key}")
            for col,value in wanted.pop(key).items():
                if isinstance(value,(float,np.floating)):
                    ok=math.isclose(float(row[col]),value,rel_tol=0.,abs_tol=tol)
                else:
                    ok=row[col]==str(value)
                if not ok:
                    raise ValueError(f"{path}:{i} {key} {col}={row[col]}，应为 {value}")
    if wanted:
        raise ValueError(f"{path}: 缺少 {len(wanted)} 条记录，如 {next(iter(wanted))}")


def load_partition(path, y, ix, fusion):
    methods=ARMS+('reference',) if fusion else METHODS
    with np.load(path,allow_pickle=False) as z:
        required={'indices','steps',*methods}
        if not fusion:
            required.add('y')
        if required-set(z.files):
            raise ValueError(f"{path}: 缺少字段 {sorted(required-set(z.files))}")
        check_indices(z['indices'],ix,path)
        if not fusion:
            truth=partition(z['y'],len(y),path)
            if not np.array_equal(truth,y):
                raise ValueError(f"{path}: 真实标签与数据集不一致")
        steps=step_count(z['steps'],path)
        labels={m:partition(z[m],len(y),f"{path} {m}") for m in methods}
    return steps,labels


def collect(fusion=False):
    """Re-score a complete grid, without PCA, graph construction, or clustering."""
    digits=ROOT/'datasets/Digits/digits.npz'
    cifar=ROOT/'datasets/CIFAR-10/labels.npy'
    prefixes=('','fusion_') if fusion else ('',)
    paths=[OUT/f'{p}{name}_{s}.npz' for p in prefixes for name in SETS for s in SEEDS]
    require_files([digits,cifar,OUT/'dino.npz',*paths])
    read_features(OUT/'dino.npz',384)
    with np.load(digits,allow_pickle=False) as data:
        yd=partition(data['labels'],1797,digits)
    yc=partition(np.load(cifar,allow_pickle=False)[TEST_INDICES],10000,cifar)
    rows=[]
    summary=[]
    methods=ARMS if fusion else METHODS
    for name in SETS:
        y,ix=(yd,np.arange(len(yd))) if name=='Digits' else (yc,TEST_INDICES)
        for s in SEEDS:
            steps,labels=load_partition(OUT/f'{name}_{s}.npz',y,ix,False)
            if fusion:
                path=OUT/f'fusion_{name}_{s}.npz'
                t,other=load_partition(path,y,ix,True)
                if t!=steps or adjusted_rand_score(labels['E0.375'],other['reference'])!=1.:
                    raise ValueError(f"{path}: 自动停止步数或参照分区与主实验不符")
                labels=other
            params={'E0.375':steps,'D12':12,'D1':1,'A0.5':1}
            for m in methods:
                row=dict(setting=name,seed=s,method=m) if fusion else dict(
                    setting=name,seed=s,n=len(y),method=m,steps=params.get(m,''),clusters=10)
                rows.append({**row,**sc.score(y,labels[m],10)})
        for m in methods:
            group=[r for r in rows if r['setting']==name and r['method']==m]
            item=dict(setting=name,method=m,seeds=len(group))
            for k in ('ari','nmi','acc'):
                item[k]=mean(r[k] for r in group)
                item[k+'_sd']=stdev(r[k] for r in group)
            summary.append(item)
    return rows,summary


def audit(fusion=False, *, write=False):
    prefix='fusion_' if fusion else ''
    runs=OUT/f'{prefix}runs.csv'
    summary=OUT/f'{prefix}summary.csv'
    records,groups=collect(fusion)
    if write:
        # Both tables are computed before replacing either file.
        sc.save_csv(runs,records)
        sc.save_csv(summary,groups)
    else:
        require_files([runs,summary])
        compare_csv(runs,records,('setting','seed','method'))
        compare_csv(summary,groups,('setting','method'))
    action='更新完成' if write else '只读核验通过'
    print(f"{action}  {runs.name} {len(records)} 行，{summary.name} {len(groups)} 行")


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--sets',nargs='+',choices=SETS,help='Run selected settings. Partial runs only save NPZ files.')
    cli.add_argument('--resume',action='store_true')
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--audit',action='store_true',help='Check all partitions and both CSVs without writing.')
    mode.add_argument('--summarize',action='store_true',help='Rebuild both CSVs from the complete NPZ grid.')
    args=cli.parse_args()
    if (args.audit or args.summarize) and (args.sets or args.resume):
        cli.error('--audit / --summarize require the complete grid and cannot use --sets / --resume')
    with threadpool_limits(1):
        if args.audit or args.summarize:
            audit(write=args.summarize)
        else:
            OUT.mkdir(exist_ok=True,parents=True)
            settings=tuple(dict.fromkeys(args.sets or SETS))
            for name in settings:
                for seed in SEEDS:
                    if not args.resume or not (OUT/f'{name}_{seed}.npz').exists():
                        run(name,seed)
            if set(settings)==set(SETS):
                audit(write=True)
            else:
                print('部分设置已保存为 NPZ，未更新 CSV。全部分区齐备后请运行 python transfer.py --summarize')
