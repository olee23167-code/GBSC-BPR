"""Check feature compression and per-image normalization on the CIFAR-10 test pool.
The stopping threshold and all graph parameters stay fixed.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
import lifting as lf
import sc_fagc as sc

from transfer import OUT, ROOT, TEST_INDICES, read_features, SEEDS

VARIANTS=('PCA40','raw512','unit512','unit40','dino_raw384','dino_unit40')


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    vec=read_features(ROOT/'results/supplement/cifar_resnet18.npz',512)
    dino=read_features(OUT/'dino.npz',384)
    ix=TEST_INDICES
    y=np.load(ROOT/'datasets/CIFAR-10/labels.npy')[ix]
    rows=[]
    for seed in SEEDS:
        for variant in VARIANTS:
            x=normalize(vec) if variant.startswith('unit') else vec
            if variant=='dino_raw384':
                x=dino
            elif variant=='dino_unit40':
                x=normalize(dino)
            if variant.endswith('40'):
                x=PCA(n_components=40,svd_solver='randomized',random_state=seed).fit_transform(x)
            pred,t=lf.fit_predict(x,'E0.375',seed)
            if variant=='PCA40':
                with np.load(ROOT/f'results/matched/test_CIFAR-ResNet18_{seed}.npz') as ref:
                    np.testing.assert_array_equal(ix,ref['indices'])
                    np.testing.assert_array_equal(y,ref['y'])
                    if int(ref['steps'])!=t or adjusted_rand_score(pred,ref['E0.375'])!=1:
                        raise ValueError(f'PCA40 seed {seed}: 参照分区或步数不符')
            rows.append(dict(seed=seed,variant=variant,steps=t,**sc.score(y,pred,10)))
            print(seed,variant,'ACC',rows[-1]['acc'],flush=True)
    sc.save_csv(OUT/'input_probe.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
