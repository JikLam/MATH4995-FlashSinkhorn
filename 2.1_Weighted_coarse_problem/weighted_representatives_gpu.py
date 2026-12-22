import numpy as np

def weighted_representatives_gpu(x,a,labels,k):
    import torch
    aa=a.double();aa=aa/aa.sum()
    mass=torch.zeros(k,device=x.device,dtype=torch.float64).index_add_(0,labels,aa)
    if bool((mass<=0).any()):raise RuntimeError('Final assignment has empty clusters')
    sums=torch.zeros((k,x.shape[1]),device=x.device,dtype=torch.float64).index_add_(0,labels,x.double()*aa[:,None])
    return sums/mass[:,None],mass
