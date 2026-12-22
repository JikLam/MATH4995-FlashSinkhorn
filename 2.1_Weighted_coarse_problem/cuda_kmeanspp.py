import numpy as np

def cuda_kmeanspp(x,a,k,seed,tol=1e-4):
    """Greedy k-means++ on device: 2+floor(log(k)) candidates per round.
    Device RNG differs from sklearn; strategy retained, exact centers not promised.
    """
    import torch,math
    generator=torch.Generator(device=x.device).manual_seed(seed)
    mean=x.mean(0);z=x-mean;weights=a.to(x.dtype);trials=2+int(math.log(k))
    idx=torch.multinomial(weights,1,generator=generator);indices=[idx[0]]
    closest=((z-z[idx[0]])**2).sum(1);potential=(closest*weights).sum()
    for _ in range(1,k):
        draws=torch.rand(trials,device=x.device,dtype=x.dtype,generator=generator)*potential
        candidates=torch.searchsorted(torch.cumsum(closest*weights,0),draws).clamp_max(len(x)-1)
        centers=z[candidates]
        distances=((z*z).sum(1)[None,:]+(centers*centers).sum(1)[:,None]-2*centers@z.T).clamp_min(0)
        updated=torch.minimum(closest[None,:],distances)
        potentials=(updated*weights[None,:]).sum(1);best=potentials.argmin()
        indices.append(candidates[best]);closest=updated[best];potential=potentials[best]
    indices=torch.stack(indices)
    return {'initial_centers':x[indices].clone(),'initial_indices':indices,'mean':mean,'absolute_tolerance':float(x.var(0,unbiased=False).mean()*tol)}
