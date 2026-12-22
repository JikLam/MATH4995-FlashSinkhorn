"""Two-dimensional squared distances, FP64 marginal sums, one block per 64x64 tile."""
import triton
import triton.language as tl
import torch

@triton.jit
def partials(X,Y,F,G,R,C,eps,N:tl.constexpr,M:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    j=tl.program_id(1)*B+tl.arange(0,B)
    x0=tl.load(X+2*i,i<N,0.)
    x1=tl.load(X+2*i+1,i<N,0.)
    y0=tl.load(Y+2*j,j<N,0.)
    y1=tl.load(Y+2*j+1,j<N,0.)
    f=tl.load(F+i,i<N,0.).to(tl.float64)
    g=tl.load(G+j,j<N,0.).to(tl.float64)
    dx=x0[:,None]-y0[None,:]
    dy=x1[:,None]-y1[None,:]
    u=f[:,None]+g[None,:]-(dx*dx+dy*dy)
    p=tl.where((i[:,None]<N)&(j[None,:]<N),tl.exp(u/tl.load(eps)),0.)
    tl.store(R+tl.program_id(1)*N+i,tl.sum(p,axis=1),i<N)
    tl.store(C+tl.program_id(0)*N+j,tl.sum(p,axis=0),j<N)

def make_check(X,Y,e):
    n=len(X);m=triton.cdiv(n,64)
    assert X.shape==Y.shape==(n,2) and X.is_contiguous() and Y.is_contiguous()
    R=torch.empty((m,n),dtype=torch.float64,device=X.device)
    C=torch.empty_like(R)
    eps=torch.tensor([e],dtype=torch.float64,device=X.device)
    def check(f,g):
        partials[(m,m)](X,Y,f,g,R,C,eps,n,m,64,num_warps=4)
        return tuple(float((z.sum(0)/(n*n)-1/n).abs().sum()) for z in (R,C))
    return check
