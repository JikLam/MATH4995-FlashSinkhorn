import sys,json,time,random,hashlib
from pathlib import Path
import numpy as np
import torch as t
from margins import make_check
sys.path.insert(0,'source/torch-ext')
from flash_sinkhorn.sinkhorn_solvers import sinkhorn_flashstyle_symmetric as solve
t.backends.cuda.matmul.allow_tf32=False
t.set_num_threads(2)
sync=t.cuda.synchronize
clock=time.perf_counter
cfg=json.load(open('config.json'))
epsilons=cfg['epsilon']
p=Path('inputs/porto.npz')
assert hashlib.sha256(p.read_bytes()).hexdigest()==json.load(open('frozen.json'))['porto']['sha256']
raw=np.load(p)
assert raw['x'].shape==raw['y'].shape==(35000,2)
root=Path('results');root.mkdir()
def save(p,data):p.write_text(json.dumps(data,indent=2,allow_nan=False))
def points(n,scale=1):
    global x,y,a,b,X,Y,w
    v=np.array([12,8]) if scale!=1 else 0
    x,y=[t.tensor((raw[k][:n]+v)/scale,device='cuda',dtype=t.float32) for k in ('x','y')]
    a=b=t.full((n,),1/n,device='cuda',dtype=t.float32)
    X,Y=x.double(),y.double()
    w=1/n
def call(e,n,f,g,cb=None):
    return solve(x,y,a,b,eps=e,n_iters=n-1,use_epsilon_scaling=False,last_extrapolation=False,
       f_init=f,g_init=g,return_n_iters=True,allow_tf32=False,autotune=False,fused=True,
       check_every=24,marginal_check=cb)
def coupling(f,g,e):
    for u,v in zip(X.split(512),f.double().split(512)):
        c=((u[:,None,0]-Y[None,:,0])**2+(u[:,None,1]-Y[None,:,1])**2)
        yield c,t.exp((v[:,None]+g.double()[None,:]-c)/e)*(w*w)
def check(f,g,e):
    col=t.zeros_like(Y[:,0]);row=t.zeros((),device='cuda',dtype=t.float64)
    for _,P in coupling(f,g,e):
        row+=(P.sum(1)-w).abs().sum();col+=P.sum(0)
    return float(row),float((col-w).abs().sum())
def quality(f,g,e):
    vals=t.zeros(6,device='cuda',dtype=t.float64)
    for c,P in coupling(f,g,e):
        vals[0]+=P.sum();vals[1]+=(P*c).sum()
        for i,d in enumerate([.25,.5,1,2]):vals[i+2]+=(P*(c<=d*d)).sum()
    mass,cost,*shares=vals.tolist()
    return dict(mass=mass,cost=cost,shares=[s/mass for s in shares],
                dual=float(f.double().mean()+g.double().mean())-e*(mass-1))
def dense(e):
    c=((X[:,None,:]-Y[None,:,:])**2).sum(2)
    f=g=t.zeros_like(X[:,0])
    for j in range(48):
        F=-e*(t.logsumexp((g[None,:]-c)/e,1)+np.log(w))
        G=-e*(t.logsumexp((f[:,None]-c)/e,0)+np.log(w))
        f,g=(F,G) if not j else ((f+F)/2,(g+G)/2)
    return t.exp((f[:,None]+g[None,:]-c)/e)*(w*w)
print(t.__version__,t.cuda.get_device_name())
validation=[]
for e in epsilons:
    print('validate',e)
    points(256)
    ref=dense(e)
    f,g,n=call(e,48,t.zeros_like(a),t.zeros_like(b))
    c,P=next(coupling(f,g,e))
    err=float((P-ref).abs().sum()/ref.sum())
    r,s=check(f,g,e)
    assert abs(r-float((P.sum(1)-w).abs().sum()))<1e-10
    assert abs(s-float((P.sum(0)-w).abs().sum()))<1e-10
    points(256,24)
    F,G,n=call(e/576,48,t.zeros_like(a),t.zeros_like(b))
    _,Q=next(coupling(F,G,e/576))
    scale=float((P-Q).abs().sum()/P.sum())
    validation.append(dict(eps=e,relative_plan_l1=err,scaled_l1=scale,flash_cost=float((P*c).sum()),dense_cost=float((ref*c).sum())))
    print(validation[-1]);save(root/'validation.json',validation)
    assert n==48 and err<.01 and scale<.01
def run(e,tag,tol,cap):
    print('start',e,tag)
    folder=root/str(e);folder.mkdir(exist_ok=True)
    hist=[]
    mass_check=make_check(X,Y,e)
    limit=cfg['reference_seconds'] if tag=='strict' else cfg['seconds']
    def observe(n,f,g):
        sync();before=clock()
        r,s=mass_check(f,g)
        sync();duration=clock()-before
        if not np.isfinite([r,s]).all():raise ValueError('nonfinite check')
        hist.append([n,r,s,duration*1000])
        if n and n%960==0:print('checkpoint',e,tag,n,max(r,s))
        return max(r,s)<=tol or clock()-begin>=limit
    sync();begin=clock()
    f,g=t.zeros_like(a),t.zeros_like(b)
    sync();init=clock()-begin
    assert not observe(0,f,g)
    f,g,n=call(e,cap,f,g,observe)
    sync();wall=1000*(clock()-begin)
    checks=sum(j[3] for j in hist)
    assert hist[-1][0]==n
    loss=max(hist[-1][1:3])
    delta=max(abs(a-b) for a,b in zip(check(f,g,e),hist[-1][1:3]))
    assert delta<1e-8,delta
    result=dict(n_points=len(x),recheck_delta=delta,eps=e,tag=tag,tol=tol,cap=cap,updates=n,error=loss,status='pass' if loss<=tol else ('cap' if n==cap else 'time'),
        whole_ms=wall,init_ms=init*1000,checks_ms=checks,solver_ms=wall-checks-init*1000,**quality(f,g,e))
    save(folder/(tag+'.json'),dict(summary=result,history=hist))
    np.savez(folder/(tag+'.npz'),f=f.cpu().numpy(),g=g.cpu().numpy())
    print(tag,e,n,loss,result['status'])
    return result
N=cfg['N']
scaling=[]
for e in epsilons:
    print('full 35K scaling and marginal validation',e)
    points(N)
    f,g,n=call(e,48,t.zeros_like(a),t.zeros_like(b))
    direct=check(f,g,e)
    fast=make_check(X,Y,e)(f,g)
    delta=max(abs(i-j) for i,j in zip(direct,fast))
    assert delta<1e-8,delta
    points(N,24)
    F,G,n=call(e/576,48,t.zeros_like(a),t.zeros_like(b))
    scaledX,scaledY=X,Y
    scaled=check(F,G,e/576)
    F=F.double()*576;G=G.double()*576
    points(N)
    mass=t.zeros((),device='cuda',dtype=t.float64)
    diff=t.zeros_like(mass)
    for i,(c,P) in enumerate(coupling(f,g,e)):
        # Reconstruct the normalized-coordinate plan with its actual rounded inputs.
        sl=slice(512*i,512*(i+1))
        U=scaledX[sl]
        D=((U[:,None,0]-scaledY[None,:,0])**2+(U[:,None,1]-scaledY[None,:,1])**2)
        Q=t.exp((F[sl,None]+G[None,:]-576*D)/e)*(w*w)
        diff+=(P-Q).abs().sum();mass+=P.sum()
    scaling.append(dict(eps=e,n=N,updates=n,original=direct,normalized=scaled,relative_plan_l1=float(diff/mass),check_delta=delta))
    save(root/'scaling.json',scaling)
    np.savez(root/f'validation_{e}.npz',f=f.cpu().numpy(),g=g.cpu().numpy(),F_rescaled=F.cpu().numpy(),G_rescaled=G.cpu().numpy())
points(N)
records={e:[] for e in epsilons}
for e in epsilons:
    run(e,'warm',cfg['tol'],48)
rng=random.Random(cfg['seed'])
for rep in range(cfg['repetitions']):
    order=epsilons.copy();rng.shuffle(order)
    for e in order:records[e].append(run(e,'rep'+str(rep),cfg['tol'],cfg['cap']))
for e in epsilons:
    records[e].append(run(e,'strict',cfg['strict'],cfg['reference_cap']))
    save(root/str(e)/'complete.json',records[e])
