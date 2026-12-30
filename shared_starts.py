"""Secondary test: common initial image indices across all methods.

Use the same ten k-means++ draws in PCA space. Report every single start,
not the best score, and retain assignments for an independent audit.
"""
import argparse
import numpy as np
from sklearn.cluster import KMeans,kmeans_plusplus
from threadpoolctl import threadpool_limits
from adaptive import cases, read_pool, prepare, OUT, case_path, scale

STARTS = 10
SHARED = ('F50','F90','F100','Mean','Shuffle','Within','Ball','Point','Adaptive',
          'Centered','CenteredShuffle')


def path_for(name,seed):
    return OUT/f'common_{name}_{seed}.npz'


def experiment(resume):
    for name,seed in cases('test'):
        path = path_for(name,seed)
        if resume and path.exists():
            continue
        x,_,ix = read_pool('test',name,seed)
        b,r,weights,stats = prepare(x,seed)
        with np.load(case_path('test',name,seed)) as reference:
            np.testing.assert_array_equal(reference['indices'],ix)
            for key,values in stats.items():
                np.testing.assert_allclose(reference[key],values,rtol=1e-8,atol=1e-12)
        avg = weights['Adaptive'].mean()
        weights['Centered'] = .5+.5*(weights['Adaptive']-avg)
        weights['CenteredShuffle'] = .5+.5*(weights['Shuffle']-avg)
        # Each run chooses a set of common image IDs. No clustering labels are used.
        indices = np.stack([kmeans_plusplus(x,10,random_state=65537+10*seed+j)[1]
                            for j in range(STARTS)])
        output = dict(starts=indices)
        for method in SHARED:
            lam = weights[method]
            z = scale.normalize(b+lam[:,None]*r)
            if method.startswith('Centered'):
                np.testing.assert_allclose(lam.mean(),.5)
            output[method] = np.stack([
                KMeans(10,init=z[ids].copy(),n_init=1,random_state=0,
                       algorithm='lloyd').fit_predict(z).astype(np.uint8) for ids in indices])
        tmp = path.with_suffix('.part.npz')
        np.savez_compressed(tmp,**output)
        tmp.replace(path)
        print('common initialization',name,seed,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--resume',action='store_true')
    with threadpool_limits(1):
        experiment(cli.parse_args().resume)
