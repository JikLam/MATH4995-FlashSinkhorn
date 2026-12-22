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
intervals=[4,8,12,24]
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

def run(stage,k):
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
        return diag['max_relative_l1']<=.001
    sync()
    begin=clock()
    if stage!='coarse' and observe(0,*start):
        f,g=start;used=0
    else:
        f,g,used=call(problem,start,2400,k,observe)
    sync()
    wall=(clock()-begin)*1000
    checks=sum(r['check_ms'] for r in history)
    assert used==history[-1]['updates'] and history[-1]['max_relative_l1']<=.001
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
    f,g,h,r=run('coarse',24)
    save(folder/'setup.json',dict(history=h,summary=r))
    shift=A@f.double()/A.sum()
    F,G=f.double()-shift,g.double()+shift
    starts['soft']=tuple(z.float() for z in lift(x,y,cx,cy,A,B,F,G,.1))
    starts['direct']=tuple(z.float() for z in direct_lift(L,R,F,G))
    for name in ['soft','direct']:verify(name,full,starts[name])
    save(folder/'equivalence.json',tests)
    np.savez(folder/'initial.npz',**{s+key:array(v) for s,pair in starts.items() for key,v in zip(('_f','_g'),pair)})
    print(seed,'equivalence passed')
    rng=random.Random(int(seed))
    rows=[]
    for rep in range(3):
        jobs=[(s,k) for s in starts for k in intervals]
        rng.shuffle(jobs)
        for s,k in jobs:
            print(seed,rep,s,k)
            f,g,h,r=run(s,k)
            if s!='coarse':
                for metric in ['transport_cost','dual_objective']:
                    ref=refs[seed][metric]
                    r[metric+'_relative_difference']=abs(r[metric]-ref)/abs(ref)
            tag=f'{rep}_{s}_{k}'
            r.update(rep=rep,order=len(rows),tag=tag)
            save(folder/(tag+'.json'),dict(history=h,summary=r))
            np.savez(folder/(tag+'.npz'),f=array(f),g=array(g))
            rows.append(r)
    save(folder/'complete.json',rows)
