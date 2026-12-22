import numpy as np

def cpu_lloyd(x,a,setup,max_iter=20,tol=1e-4):
    from sklearn.cluster._kmeans import _kmeans_single_lloyd
    labels,inertia,centers,used=_kmeans_single_lloyd(setup['centered_data'],np.asarray(a,dtype='float32'),setup['initial_centers']-setup['mean'],max_iter=max_iter,tol=setup['absolute_tolerance'],n_threads=2)
    return labels.copy(),{'lloyd_updates':int(used),'inertia':float(inertia),'absolute_tolerance':setup['absolute_tolerance'],'empty_reseeds':None,'strict_convergence':None,'implementation':'sklearn1.6.1 original _kmeans_single_lloyd, n_threads2'}
