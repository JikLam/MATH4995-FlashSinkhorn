import numpy as np

def shared_kmeanspp(x,a,k,seed,tol=1e-4):
    """Reproduce sklearn's centered greedy++ setup. Recomputed/timed per trial."""
    from sklearn.cluster import kmeans_plusplus
    from sklearn.cluster._kmeans import _tolerance
    x=np.asarray(x,dtype='float32');weights=np.asarray(a,dtype='float32')
    mean=x.mean(axis=0);centered=x-mean
    _,indices=kmeans_plusplus(centered,n_clusters=k,sample_weight=weights,random_state=seed)
    return {'initial_centers':x[indices].copy(),'initial_indices':indices,'mean':mean,'centered_data':centered,'absolute_tolerance':float(_tolerance(x,tol))}
