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
from method import cuda_kmeanspp,gpu_lloyd,weighted_representatives_gpu,lift,direct_lift
points(cfg['N'])
e=cfg['epsilon']
mass_check=make_check(X,Y,e)
start=clock()
folder=root/'joint';folder.mkdir()
print(t.__version__,t.cuda.get_device_name())
widths=json.load(open('grid.json'))
def fit(z,w,k,seed,algo):
    if algo=='grid':
        width=widths[str(k)+('x' if seed==4995 else 'y')]
        cells=t.floor((z.double()+z.new_tensor([12,8]).double())/width).long()
        ids,labels=t.unique(cells[:,0]*10000+cells[:,1],sorted=True,return_inverse=True)
        assert len(ids)==k
        meta=dict(width=width)
    else:
        initial=cuda_kmeanspp(z,w,k,seed)
        ids=initial['initial_indices']
        if algo=='lloyd':
            labels,meta=gpu_lloyd(z,w,initial['initial_centers'],initial['mean'],initial['absolute_tolerance'],20)
        else:
            assert algo=='mini'
            u=z-initial['mean'];centers=initial['initial_centers']-initial['mean']
            rng=t.Generator(device=z.device).manual_seed(seed+1000)
            def assign(v):return ((centers*centers).sum(1)[None,:]-2*v@centers.T).argmin(1)
            sums=t.zeros_like(centers);counts=t.zeros(k,device=z.device)
            ones=t.ones(cfg['batch'],device=z.device)
            for _ in range(cfg['steps']):
                v=u[t.randint(len(u),(cfg['batch'],),generator=rng,device=z.device)]
                idx=assign(v)
                sums.index_add_(0,idx,v);counts.index_add_(0,idx,ones)
                centers=t.where(counts[:,None]>0,sums/counts[:,None].clamp_min(1),centers)
            labels=assign(u)
            empty=t.where(t.bincount(labels,minlength=k)==0)[0]
            for dest in empty:
                dist=(u-centers[labels]).square().sum(1)
                dist[t.bincount(labels,minlength=k)[labels]<2]=-1
                labels[dist.argmax()]=dest
            meta=dict(empty=len(empty),seed=seed+1000)
    centers,masses=weighted_representatives_gpu(z,w,labels,k)
    return labels,centers,masses/masses.sum(),ids,meta
def trial(tag,rep,arm,k,tol,algo,full=.001,warm=False):
    print('start',tag,rep,arm,k,tol,algo,full,round(clock()-start,1))
    hist=[];ch=[];arrays={};meta={}
    fit_ms=coarse_ms=transfer_ms=0.
    def observe(n,f,g):
        sync();before=clock()
        r,s=mass_check(f,g)
        sync();duration=clock()-before
        if not np.isfinite([r,s]).all():raise ValueError('nonfinite check')
        hist.append([n,r,s,duration*1000])
        if n and n%960==0:print('checkpoint',tag,n,max(r,s))
        return max(r,s)<=full
    def reduced(n,f,g):
        P=A[:,None]*B[None,:]*t.exp((f.double()[:,None]+g.double()[None,:]-C)/e)
        r=float((P.sum(1)-A).abs().sum()/A.sum())
        s=float((P.sum(0)-B).abs().sum()/B.sum())
        assert np.isfinite([r,s]).all()
        ch.append([n,r,s])
        return max(r,s)<=tol
    sync();begin=clock()
    if arm=='zero':
        f0,g0=t.zeros_like(a),t.zeros_like(b)
    else:
        lx,U,A,ix,mx=fit(x,a,k,4995,algo)
        ly,V,B,iy,my=fit(y,b,k,4996,algo)
        sync();mid=clock();fit_ms=1000*(mid-begin)
        origin=(A@U+B@V)/(A.sum()+B.sum())
        C=((U[:,None,:]-V[None,:,:])**2).sum(2)
        F,G,steps=solve((U-origin).float(),(V-origin).float(),A.float(),B.float(),eps=e,
            n_iters=4799,use_epsilon_scaling=False,last_extrapolation=False,return_n_iters=True,
            allow_tf32=False,autotune=False,fused=True,check_every=24,marginal_check=reduced)
        assert steps==ch[-1][0] ,ch[-1]
        shift=A@F.double()/A.sum()
        F,G=F.double()-shift,G.double()+shift
        sync();end=clock();coarse_ms=1000*(end-mid)
        pair=lift(x,y,U,V,A,B,F,G,e) if arm=='soft' else direct_lift(lx,ly,F,G)
        f0,g0=[z.float() for z in pair]
        sync();transfer_ms=1000*(clock()-end)
    sync();init=1000*(clock()-begin)
    if observe(0,f0,g0):f,g,n=f0,g0,0
    else:f,g,n=call(e,48 if warm else 12000,f0,g0,observe)
    sync();wall=1000*(clock()-begin)
    checks=sum(j[3] for j in hist)
    loss=max(hist[-1][1:3])
    assert n==hist[-1][0] and (warm or loss<=full)
    delta=max(abs(i-j) for i,j in zip(check(f,g,e),hist[-1][1:3]))
    assert delta<1e-8
    if k:
        arrays=dict(lx=lx,ly=ly,U=U,V=V,A=A,B=B,F=F,G=G,ix=ix,iy=iy)
        meta=dict(source=mx,target=my)
    result=dict(algo=algo,passed=(not k or max(ch[-1][1:])<=tol) and loss<=full,tag=tag,full=full,rep=rep,arm=arm,k=k,tol=tol,fit_ms=fit_ms,coarse_ms=coarse_ms,transfer_ms=transfer_ms,
        coarse_updates=ch[-1][0] if ch else 0,coarse_error=max(ch[-1][1:]) if ch else None,
        initial_error=max(hist[0][1:3]),updates=n,error=loss,recheck_delta=delta,
        whole_ms=wall,init_ms=init,checks_ms=checks,solver_ms=wall-checks-init,**quality(f,g,e))
    save(folder/(tag+'.json'),dict(summary=result,history=hist,coarse_history=ch,meta=meta))
    arrays.update(f=f,g=g,f0=f0,g0=g0)
    np.savez_compressed(folder/(tag+'.npz'),**{key:v.cpu().numpy() for key,v in arrays.items()})
    print('end',tag,n,round(wall),result['coarse_updates'])
    return result
jobs=[]
rng=random.Random(cfg['seed'])
import statistics
def schedule(choices,full):
    for rep in range(cfg['reps']):
        block=[(rep,'zero',0,None,'zero',full)]+[(rep,m,k,q,'grid',full) for m,k,q in choices]
        rng.shuffle(block);jobs.extend(block)
    save(root/'schedule.json',jobs)
choices=[(m,k,q) for m in ('soft','direct') for k in cfg['ks'] for q in cfg['qs']]
schedule(choices,.001)
trial('warm0',-1,'zero',0,None,'zero',warm=True)
for k in cfg['ks']:
    for algo in cfg['algorithms']:
        for m in ('soft','direct'):trial('warm'+algo+m+str(k),-1,m,k,.001,algo,warm=True)
rows=[]
for i,job in enumerate(jobs):
    if i<cfg['skip']:continue
    if clock()-start>1390:break
    rows.append(trial(str(i),*job))
    if i==170:
        def score(choice):
            vals=[r['whole_ms'] for r in rows if (r['arm'],r['k'],r['tol'])==choice and r['passed']]
            return statistics.median(vals) if len(vals)==3 else float('inf')
        strict=set()
        for m in ['direct','soft']:
            strict.add(min([c for c in choices if c[0]==m],key=score))
            strict.add((m,750,.0005))
        print('strict choices',sorted(strict))
        schedule(sorted(strict),.0001)
save(folder/'complete.json',rows)
