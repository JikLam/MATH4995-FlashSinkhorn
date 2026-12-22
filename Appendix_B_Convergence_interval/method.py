"""Matched CPU/GPU KMeans and shared unchanged downstream GPU OT."""
import numpy as np

def shared_kmeanspp(x,a,k,seed,tol=1e-4):
    """Reproduce sklearn's centered greedy++ setup. Recomputed/timed per trial."""
    from sklearn.cluster import kmeans_plusplus
    from sklearn.cluster._kmeans import _tolerance
    x=np.asarray(x,dtype='float32');weights=np.asarray(a,dtype='float32')
    mean=x.mean(axis=0);centered=x-mean
    _,indices=kmeans_plusplus(centered,n_clusters=k,sample_weight=weights,random_state=seed)
    return {'initial_centers':x[indices].copy(),'initial_indices':indices,'mean':mean,'centered_data':centered,'absolute_tolerance':float(_tolerance(x,tol))}

def cpu_lloyd(x,a,setup,max_iter=20,tol=1e-4):
    from sklearn.cluster._kmeans import _kmeans_single_lloyd
    labels,inertia,centers,used=_kmeans_single_lloyd(setup['centered_data'],np.asarray(a,dtype='float32'),setup['initial_centers']-setup['mean'],max_iter=max_iter,tol=setup['absolute_tolerance'],n_threads=2)
    return labels.copy(),{'lloyd_updates':int(used),'inertia':float(inertia),'absolute_tolerance':setup['absolute_tolerance'],'empty_reseeds':None,'strict_convergence':None,'implementation':'sklearn1.6.1 original _kmeans_single_lloyd, n_threads2'}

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

def weighted_representatives_gpu(x,a,labels,k):
    import torch
    aa=a.double();aa=aa/aa.sum()
    mass=torch.zeros(k,device=x.device,dtype=torch.float64).index_add_(0,labels,aa)
    if bool((mass<=0).any()):raise RuntimeError('Final assignment has empty clusters')
    sums=torch.zeros((k,x.shape[1]),device=x.device,dtype=torch.float64).index_add_(0,labels,x.double()*aa[:,None])
    return sums/mass[:,None],mass

def coarse_solve_gpu(cx,cy,A,B,eps,tolerance,max_updates=2400,block=24):
    """Reduced Flash OT stays on GPU, including stopping checks and captured plan.

    Caller performs all compilation/warmup separately. No memory-peak resets.
    Diagnostic geometry uses original FP64 weighted centroids.
    """
    import torch
    from flash_sinkhorn.sinkhorn_solvers import sinkhorn_flashstyle_symmetric
    A=A.double();B=B.double();A=A/A.sum();B=B/B.sum();cx=cx.double();cy=cy.double()
    origin=(A@cx+B@cy)/(A.sum()+B.sum());u=(cx-origin).float();v=(cy-origin).float();a=A.float();b=B.float()
    C=(((cx*cx).sum(1)[:,None]+(cy*cy).sum(1)[None,:])-2*cx@cy.T).clamp_min(0)
    f=torch.zeros_like(a);g=torch.zeros_like(b);steps=0;history=[]
    while steps<max_updates:
        used_block=min(block,max_updates-steps)
        f,g,used=sinkhorn_flashstyle_symmetric(u,v,a,b,eps=eps,n_iters=used_block-1,use_epsilon_scaling=False,last_extrapolation=False,allow_tf32=False,f_init=f,g_init=g,return_n_iters=True)
        assert used==used_block;steps+=used
        P=A[:,None]*B[None,:]*torch.exp((f.double()[:,None]+g.double()[None,:]-C)/eps)
        source=(P.sum(1)-A).abs().sum()/A.sum();target=(P.sum(0)-B).abs().sum()/B.sum()
        error=float(torch.maximum(source,target));history.append({'actual_updates':steps,'max_relative_l1':error})
        if not np.isfinite(error):raise RuntimeError('Nonfinite reduced coupling')
        if error<=tolerance:break
    if error>tolerance:raise RuntimeError('Reduced OT did not reach declared mass tolerance')
    F=f.double();G=g.double();shift=(A@F)/A.sum();F=F-shift;G=G+shift
    P=A[:,None]*B[None,:]*torch.exp((F[:,None]+G[None,:]-C)/eps)
    state={'source_centroids':cx,'target_centroids':cy,'A':A,'B':B,'F':F,'G':G,'plan':P,'cost':C,'native_centered_source_fp32':u,'native_centered_target_fp32':v,'native_source_weights_fp32':a,'native_target_weights_fp32':b,'shared_origin':origin}
    return state,{'actual_updates':steps,'mass_error':error,'history':history}

def lift(x,y,cx,cy,A,B,F,G,eps):
    import torch
    # Float64 stable soft transforms; return standard-form original-point potentials.
    def transform(u,v,weights,potential):
        C=((u*u).sum(1)[:,None]+(v*v).sum(1)[None,:]-2*u@v.T).clamp_min(0)
        return -eps*torch.logsumexp(torch.log(weights)[None,:]+(potential[None,:]-C)/eps,dim=1)
    return transform(x.double(),cy.double(),B.double(),G.double()),transform(y.double(),cx.double(),A.double(),F.double())

def diagnostics(x,y,a,b,f,g,eps,row_block=256,gradients=False):
    import torch
    x=x.double();y=y.double();a=a.double();b=b.double();f=f.double();g=g.double()
    cols=torch.zeros_like(b);rows=[];cost=torch.zeros((),dtype=x.dtype,device=x.device)
    gx=[];pty=torch.zeros_like(y) if gradients else None
    for start in range(0,len(x),row_block):
        u=x[start:start+row_block]
        C=((u*u).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*u@y.T).clamp_min(0)
        logP=torch.log(a[start:start+row_block])[:,None]+torch.log(b)[None,:]+(f[start:start+row_block,None]+g[None,:]-C)/eps
        P=torch.exp(logP);r=P.sum(1);cols+=P.sum(0);rows.append(r);cost+=(P*C).sum()
        if gradients:gx.append(2*(r[:,None]*u-P@y));pty+=P.T@u
    rows=torch.cat(rows);mass=rows.sum()
    result={'source_relative_l1':float((rows-a).abs().sum()/a.sum()),'target_relative_l1':float((cols-b).abs().sum()/b.sum()),'total_plan_mass':float(mass),'dual_objective':float(a@f+b@g-eps*(mass-a.sum()*b.sum())),'transport_cost':float(cost),'unrepaired_plan_objective':float(rows@f+cols@g-eps*mass+eps*a.sum()*b.sum())}
    result['max_relative_l1']=max(result['source_relative_l1'],result['target_relative_l1'])
    arrays={'row_masses':rows.cpu().numpy(),'column_masses':cols.cpu().numpy()}
    if gradients:arrays.update(gx=torch.cat(gx).cpu().numpy(),gy=(2*(cols[:,None]*y-pty)).cpu().numpy())
    return result,arrays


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


def direct_lift(source_labels,target_labels,F,G):
    """Copy standard coarse dual potentials to original cluster members."""
    return F[source_labels],G[target_labels]
