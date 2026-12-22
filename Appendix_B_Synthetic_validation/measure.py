import sys, json, time, random, hashlib, csv
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'source/torch-ext')
from flash_sinkhorn.sinkhorn_solvers import sinkhorn_flashstyle_symmetric as continuous
from flash_sinkhorn.unmodified import sinkhorn_flashstyle_symmetric as original
from method import lift,direct_lift,diagnostics
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(2)
sync=torch.cuda.synchronize
clock=time.perf_counter
print(torch.__version__,torch.cuda.get_device_name())
intervals=[24]
from method import cuda_kmeanspp,gpu_lloyd,weighted_representatives_gpu
cfg=json.load(open('config.json'))
refs=json.load(open('references.json'))
def call(problem,start,n,k=24,callback=None):
    options=dict(eps=.1,n_iters=n-1,use_epsilon_scaling=False,last_extrapolation=False,
                 allow_tf32=False,return_n_iters=True,f_init=start[0],g_init=start[1])
    if callback is None:return original(*problem,**options)
    return continuous(*problem,**options,check_every=k,marginal_check=callback)

def errors(stage,f,g):
    if stage=='coarse':
        P=A[:,None]*B[None,:]*torch.exp((f.double()[:,None]+g.double()[None,:]-C)/.1)
        s=float((P.sum(1)-A).abs().sum()/A.sum())
        t=float((P.sum(0)-B).abs().sum()/B.sum())
        return dict(source_relative_l1=s,target_relative_l1=t,max_relative_l1=max(s,t))
    return diagnostics(*full,f,g,.1)[0]

def verify(stage,problem,start):
    expected={}
    for n in (24,48):
        f,g,used=call(problem,start,n)
        assert used==n
        expected[n]=(f,g,errors(stage,f,g)['max_relative_l1'])
    for k in intervals:
        seen=[]
        def observe(n,f,g):
            seen.append(n)
            error=errors(stage,f,g)['max_relative_l1']
            if n in expected:
                F,G,e=expected[n]
                delta=max(float((f-F).abs().max()),float((g-G).abs().max()))
                tests.append(dict(stage=stage,k=k,n=n,potential_delta=delta,error_delta=abs(e-error)))
                assert delta<=1e-6 and abs(e-error)<=1e-7,tests[-1]
            return False
        f,g,used=call(problem,start,48,k,observe)
        assert used==48 and seen==list(range(k,49,k))

def run(stage,k,tol):
    problem=coarse if stage=='coarse' else full
    start=starts[stage]
    history=[]
    def observe(n,f,g):
        sync()
        tick=clock()
        diag=errors(stage,f,g)
        sync()
        elapsed=clock()-tick
        assert np.isfinite(list(diag.values())).all()
        history.append(dict(updates=n,check_ms=elapsed*1000,**diag))
        return diag['max_relative_l1']<=tol
    sync()
    begin=clock()
    if stage!='coarse' and observe(0,*start):
        f,g=start;used=0
    else:
        f,g,used=call(problem,start,2400,k,observe)
    sync()
    wall=(clock()-begin)*1000
    checks=sum(r['check_ms'] for r in history)
    assert used==history[-1]['updates'] and history[-1]['max_relative_l1']<=tol
    return f,g,history,dict(seed=seed,stage=stage,interval=k,updates=used,checks=len(history),
        solver_ms=wall-checks,checks_ms=checks,wall_ms=wall,**{key:v for key,v in history[-1].items() if key not in ('check_ms','updates')})

def save(path,obj):path.write_text(json.dumps(obj,allow_nan=False,indent=2))
def array(v):return v.cpu().numpy()
for seed,item in json.load(open('frozen.json')).items():
    print('loading',seed)
    folder=Path('results')/seed
    folder.mkdir(parents=True)
    path=Path('inputs')/(seed+'.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
    raw=np.load(path)
    x,y,cx,cy,A,B,L,R=[torch.as_tensor(raw[key],device='cuda') for key in ('x','y','source_centroids','target_centroids','A','B','source_labels','target_labels')]
    a=b=torch.full((10000,),.0001,device='cuda',dtype=torch.float32)
    full=(x,y,a,b)
    A=A.double()/A.double().sum();B=B.double()/B.double().sum()
    cx=cx.double();cy=cy.double()
    origin=(A@cx+B@cy)/(A.sum()+B.sum())
    C=((cx*cx).sum(1)[:,None]+(cy*cy).sum(1)[None,:]-2*cx@cy.T).clamp_min(0)
    coarse=((cx-origin).float(),(cy-origin).float(),A.float(),B.float())
    starts={'zero':(torch.zeros_like(a),torch.zeros_like(b)),'coarse':(torch.zeros_like(A.float()),torch.zeros_like(B.float()))}
    tests=[]
    for name,problem in [('zero',full),('coarse',coarse)]:
        print(seed,'equivalence',name)
        verify(name,problem,starts[name])
    save(folder/'equivalence.json',tests)
    def fit(z,w,fit_seed):
        initial=cuda_kmeanspp(z,w,100,fit_seed,1e-4)
        labels,meta=gpu_lloyd(z,w,initial['initial_centers'],initial['mean'],initial['absolute_tolerance'],20)
        centers,masses=weighted_representatives_gpu(z,w,labels,100)
        return labels,centers,masses,initial['initial_indices'],meta
    def trial(arm,tol,rep,order):
        global A,B,C,coarse
        print(seed,rep,arm,tol)
        tag=f'{rep}_{arm}_{tol}'
        extra={};meta={};ch=[];coarse_steps=0;fit_ms=coarse_ms=transfer_ms=0.
        sync();begin=clock()
        if arm=='zero':
            starts[arm]=(torch.zeros_like(a),torch.zeros_like(b))
        else:
            lx,X,A,ix,mx=fit(x,a,4995)
            ly,Y,B,iy,my=fit(y,b,4996)
            sync();endfit=clock()
            fit_ms=1000*(endfit-begin)
            A=A/A.sum();B=B/B.sum()
            origin=(A@X+B@Y)/(A.sum()+B.sum())
            C=((X*X).sum(1)[:,None]+(Y*Y).sum(1)[None,:]-2*X@Y.T).clamp_min(0)
            coarse=((X-origin).float(),(Y-origin).float(),A.float(),B.float())
            starts['coarse']=(torch.zeros_like(A.float()),torch.zeros_like(B.float()))
            f,g,ch,cr=run('coarse',24,tol)
            shift=A@f.double()/A.sum()
            F,G=f.double()-shift,g.double()+shift
            sync();endcoarse=clock()
            coarse_ms=1000*(endcoarse-endfit)
            pair=lift(x,y,X,Y,A,B,F,G,.1) if arm=='soft' else direct_lift(lx,ly,F,G)
            starts[arm]=tuple(z.float() for z in pair)
            sync();transfer_ms=1000*(clock()-endcoarse)
        sync();init_ms=1000*(clock()-begin)
        f,g,h,r=run(arm,24,cfg['full_tol'])
        whole=1000*(clock()-begin)
        if arm!='zero':
            extra=dict(lx=lx,ly=ly,X=X,Y=Y,A=A,B=B,F=F,G=G,ix=ix,iy=iy)
            meta=dict(source=mx,target=my,coarse=cr)
            coarse_steps=cr['updates']
        r['full_wall_ms']=r.pop('wall_ms')
        r.update(tag=tag,rep=rep,order=order,tolerance=tol,coarse_updates=coarse_steps,
            fit_ms=fit_ms,coarse_ms=coarse_ms,transfer_ms=transfer_ms,init_ms=init_ms,
            init_solver_ms=init_ms+r['solver_ms'],whole_ms=whole,
            remaining_ms=whole-init_ms-r['full_wall_ms'],initial_error=h[0]['max_relative_l1'],
            coarse_error=ch[-1]['max_relative_l1'] if ch else None)
        for key in ('dual_objective','transport_cost'):
            ref=refs[seed][key]
            r[key+'_relative_difference']=abs(r[key]-ref)/abs(ref)
        arrays={k:array(v) for k,v in extra.items()}
        if extra:r['labels']=hashlib.sha256(arrays['lx'].tobytes()+arrays['ly'].tobytes()).hexdigest()
        save(folder/(tag+'.json'),dict(summary=r,history=h,coarse_history=ch,meta=meta))
        np.savez_compressed(folder/(tag+'.npz'),f0=array(starts[arm][0]),g0=array(starts[arm][1]),f=array(f),g=array(g),**arrays)
        return r
    for s in ['zero','direct','soft']:trial(s,None if s=='zero' else .001,-1,-1)
    rng=random.Random(cfg['order_seed']+int(seed))
    rows=[]
    for rep in range(cfg['reps']):
        jobs=[('zero',None)]+[(s,t) for s in ['direct','soft'] for t in cfg['tolerances']]
        rng.shuffle(jobs)
        for s,t in jobs:rows.append(trial(s,t,rep,len(rows)))
    save(folder/'complete.json',rows)
