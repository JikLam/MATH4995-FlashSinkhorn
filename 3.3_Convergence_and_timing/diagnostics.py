import numpy as np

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
