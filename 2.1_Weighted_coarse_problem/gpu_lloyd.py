import numpy as np

def gpu_lloyd(x,a,initial_centers,mean,absolute_tolerance,max_iter=20):
    """Lloyd rules matched to sklearn1.6.1; summation order may differ on CUDA.

    Same center order, centering, FP32 sample weights, assignment score,
    label/center-shift stopping and farthest-point empty-cluster relocation.
    CPU device is permitted for mathematical tests; production requires CUDA.
    """
    import torch
    z=x-mean;centers=initial_centers-mean;k=len(centers);weights=a.to(x.dtype)
    labels_old=torch.full((len(x),),-1,device=x.device,dtype=torch.int64)
    repairs=0;strict=False;stop_reason='iteration_limit'
    def assign(c):return ((c*c).sum(1)[None,:]-2*z@c.T).argmin(dim=1)
    for step in range(max_iter):
        labels=assign(centers)
        mass=torch.zeros(k,device=x.device,dtype=x.dtype).index_add_(0,labels,weights)
        sums=torch.zeros_like(centers).index_add_(0,labels,z*weights[:,None])
        empty=torch.where(mass==0)[0]
        if len(empty):
            distances=((z-centers[labels])**2).sum(1)
            if float(distances.max())>0:
                far=torch.topk(distances,len(empty),sorted=True).indices
                for dest,idx in zip(empty,far):
                    old=labels[idx];w=weights[idx];sums[old]-=z[idx]*w;sums[dest]=z[idx]*w;mass[old]-=w;mass[dest]=w
                repairs+=len(empty)
        nonempty=mass>0;inv=mass.clamp_min(1e-30).reciprocal();new=sums*inv[:,None]
        if not bool(nonempty.all()):new[~nonempty]=new[mass.argmax()]
        shift=torch.linalg.vector_norm(new-centers,dim=1);centers=new
        if torch.equal(labels,labels_old):strict=True;stop_reason='identical_labels';break
        if float((shift*shift).sum())<=absolute_tolerance:stop_reason='center_shift';break
        labels_old=labels.clone()
    if not strict:labels=assign(centers)
    inertia=((z-centers[labels]).double().square().sum(1)*weights.double()).sum()
    return labels,{'lloyd_updates':step+1,'inertia':float(inertia),'absolute_tolerance':absolute_tolerance,'empty_reseeds':repairs,'strict_convergence':strict,'stop_reason':stop_reason}
