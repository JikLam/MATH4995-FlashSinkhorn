import numpy as np

def lift(x,y,cx,cy,A,B,F,G,eps):
    import torch
    # Float64 stable soft transforms; return standard-form original-point potentials.
    def transform(u,v,weights,potential):
        C=((u*u).sum(1)[:,None]+(v*v).sum(1)[None,:]-2*u@v.T).clamp_min(0)
        return -eps*torch.logsumexp(torch.log(weights)[None,:]+(potential[None,:]-C)/eps,dim=1)
    return transform(x.double(),cy.double(),B.double(),G.double()),transform(y.double(),cx.double(),A.double(),F.double())
