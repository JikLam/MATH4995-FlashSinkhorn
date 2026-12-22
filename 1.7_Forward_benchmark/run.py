"""Isolated five-method benchmark. GPU work happens only in a worker process."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import hashlib

from checkpoints import atomic_json, fingerprint, can_resume

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT

def worker(args, cfg):
    import numpy as np
    folder = ROOT / 'inputs' / f'n{args.n}_d{args.d}'
    xh, yh = [np.fromfile(folder/f'{s}.f32', dtype='<f4').reshape(args.n,args.d) for s in ('x','y')]
    ah, bh = [np.fromfile(folder/f'{s}.f32', dtype='<f4') for s in ('a','b')]
    times = []
    if args.method == 'ott_online':
        import jax
        import jax.numpy as jnp
        from ott.geometry import pointcloud
        from ott.problems.linear import linear_problem
        from ott.solvers.linear import sinkhorn
        if not any(z.platform == 'gpu' for z in jax.devices()):
            raise RuntimeError('JAX GPU unavailable')
        jax.config.update('jax_default_matmul_precision', 'highest' if args.strict_fp32 else 'tensorfloat32')
        x,y,a,b = map(jnp.asarray, (xh,yh,ah,bh))
        solver = sinkhorn.Sinkhorn(threshold=-1., min_iterations=cfg['iterations'], max_iterations=cfg['iterations'], inner_iterations=1, use_danskin=True)
        def loss(x,y):
            geom = pointcloud.PointCloud(x,y,epsilon=cfg['eps'],batch_size=256,scale_cost=1.)
            return solver(linear_problem.LinearProblem(geom,a=a,b=b)).reg_ot_cost
        fn = jax.jit(loss if args.phase == 'forward' else jax.value_and_grad(loss,argnums=(0,1)))
        def call():
            return jax.block_until_ready(fn(x,y))
        timer = 'synchronized_wall_clock'
    else:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('PyTorch CUDA unavailable')
        torch.backends.cuda.matmul.allow_tf32 = not args.strict_fp32
        x,y,a,b = [torch.tensor(z,device='cuda') for z in (xh,yh,ah,bh)]
        x.requires_grad_(args.phase != 'forward')
        y.requires_grad_(args.phase != 'forward')
        if args.method.startswith('flash_'):
            from flash_sinkhorn import SamplesLoss
            model = SamplesLoss('sinkhorn', backend=args.method.removeprefix('flash_'), eps=cfg['eps'], n_iters=cfg['iterations'], use_epsilon_scaling=False, debias=False, normalize=False, autotune=True, last_extrapolation=args.phase!='forward', allow_tf32=not args.strict_fp32)
            def loss():
                return model(a,x,b,y)
        else:
            from functools import partial
            from geomloss.sinkhorn_divergence import log_weights, sinkhorn_loop, sinkhorn_cost
            from geomloss.sinkhorn_samples import lse_genred, softmin_online, softmin_tensorized
            online = args.method == 'geomloss_online'
            softmin = partial(softmin_online,log_conv=lse_genred('SqDist(X,Y)',args.d)) if online else softmin_tensorized
            def distance(u,v):
                return ((u*u).sum(-1)[:,None]+(v*v).sum(-1)[None,:]-2*(u@v.T)).unsqueeze(0)
            def loss():
                # Cross-detach implements envelope differentiation for both inputs.
                cxy = (x,y.detach()) if online else distance(x,y.detach())
                cyx = (y,x.detach()) if online else distance(y,x.detach())
                al,bl = log_weights(a),log_weights(b)
                if not online:
                    al,bl = al.unsqueeze(0),bl.unsqueeze(0)
                _,_,g,f = sinkhorn_loop(softmin,al,bl,None,None,cxy,cyx,[cfg['eps']]*cfg['iterations'],rho=None,debias=False,last_extrapolation=args.phase!='forward')
                if not online:
                    g,f = g.squeeze(0),f.squeeze(0)
                return sinkhorn_cost(cfg['eps'],None,a,b,None,None,g,f,batch=False,debias=False,potentials=False)
        def call():
            with torch.set_grad_enabled(args.phase != 'forward'):
                value = loss()
                return value if args.phase == 'forward' else (value, torch.autograd.grad(value,(x,y)))
        timer = 'cuda_events'
    out = call()  # Compile before warmup and peak reset.
    for _ in range(cfg['warmup']):
        out = call()
    if args.method != 'ott_online':
        torch.cuda.synchronize()
        del out
        torch.cuda.reset_peak_memory_stats()
    reps = cfg['forward_repetitions' if args.phase=='forward' else 'backward_repetitions']
    for _ in range(reps):
        if args.method == 'ott_online':
            start = time.perf_counter()
            out = call()
            times.append((time.perf_counter()-start)*1000)
        else:
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            out = call()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
            del out
    peak = None if args.method=='ott_online' else torch.cuda.max_memory_allocated()/1e6
    out = call()
    value = out if args.phase=='forward' else out[0]
    if args.method!='ott_online':
        value = value.detach().cpu().item()
    else:
        value = float(value)
    if not np.isfinite(value):
        raise RuntimeError('Nonfinite OT value')
    if args.phase != 'forward':
        gradients = out[1]
        gradients = [np.asarray(g) if args.method=='ott_online' else g.detach().cpu().numpy() for g in gradients]
        if not all(np.isfinite(g).all() for g in gradients):
            raise RuntimeError('Nonfinite gradients')
        grad_dir=OUTPUT/'results'/'gradients'
        grad_dir.mkdir(parents=True,exist_ok=True)
        grad_path=grad_dir/f'{args.method}_n{args.n}_d{args.d}.npz'
        grad_tmp=grad_path.with_name(grad_path.stem+'.tmp.npz')
        np.savez(grad_tmp,gx=gradients[0],gy=gradients[1])
        os.replace(grad_tmp,grad_path)
    return {'status':'ok','method':args.method,'phase':args.phase,'n':args.n,'d':args.d,'precision':'strict_fp32' if args.strict_fp32 else 'tf32_requested','ot_value':value,'times_ms':times,'mean_ms':sum(times)/len(times),'peak_pytorch_allocated_mb':peak,'timer':timer,'gradients_sha256':hashlib.sha256(grad_path.read_bytes()).hexdigest() if args.phase!='forward' else None}

def main():
    global OUTPUT
    p=argparse.ArgumentParser()
    p.add_argument('--worker',action='store_true')
    p.add_argument('--method')
    p.add_argument('--phase',choices=['forward','backward'])
    p.add_argument('--n',type=int)
    p.add_argument('--d',type=int)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--strict-fp32',action='store_true',help='Disable TF32 in both frameworks for numerical validation')
    p.add_argument('--run-name',help='Separate output namespace; never mix precision modes in one namespace')
    args=p.parse_args()
    if args.run_name:
        import re
        if not re.fullmatch('[A-Za-z0-9_-]+',args.run_name):
            p.error('run-name must be a simple directory name')
        OUTPUT=ROOT/args.run_name
    OUTPUT.mkdir(exist_ok=True)
    cfg=json.loads((ROOT/'config.json').read_text())
    if args.smoke:
        cfg.update(warmup=1,forward_repetitions=2,backward_repetitions=2)
    if args.worker:
        target=OUTPUT/'results'/f'{args.method}_{args.phase}_n{args.n}_d{args.d}.json'
        digest=fingerprint(ROOT,cfg,args.method,args.phase,args.n,args.d,args.strict_fp32)
        try:
            result=worker(args,cfg)
        except Exception:
            result={'status':'error','method':args.method,'phase':args.phase,'n':args.n,'d':args.d,'traceback':traceback.format_exc()}
        result['fingerprint']=digest
        atomic_json(target,result)
        return 0 if result['status']=='ok' else 1
    (OUTPUT/'logs').mkdir(exist_ok=True)
    cases=[(64,4)] if args.smoke else [(n,d) for d in cfg['dims'] for n in sorted(cfg['sizes'],reverse=True)]
    for n,d in cases:
        for phase in ('forward','backward'):
            for method in cfg['methods']:
                target=OUTPUT/'results'/f'{method}_{phase}_n{n}_d{d}.json'
                grad_path=OUTPUT/'results'/'gradients'/f'{method}_n{n}_d{d}.npz'
                digest=fingerprint(ROOT,cfg,method,phase,n,d,args.strict_fp32)
                reps=cfg['forward_repetitions' if phase=='forward' else 'backward_repetitions']
                if can_resume(target,digest,reps,grad_path if phase=='backward' else None):
                    print(f'SKIP verified checkpoint: {method} {phase} n={n} d={d}',flush=True)
                    continue
                if target.exists():
                    try:
                        old=json.loads(target.read_text())
                    except ValueError:
                        old={}
                    if old.get('status')=='ok':
                        raise RuntimeError(f'Existing result is incompatible or incomplete: {target}. Choose a new --run-name; results preserved.')
                    target.rename(OUTPUT/'logs'/f'{target.stem}.previous-error-{time.time_ns()}.json')
                atomic_json(OUTPUT/'progress.json',{'method':method,'phase':phase,'n':n,'d':d,'state':'starting'})
                cmd=[sys.executable,str(Path(__file__).resolve()),'--worker','--method',method,'--phase',phase,'--n',str(n),'--d',str(d)]
                if args.smoke: cmd.append('--smoke')
                if args.strict_fp32: cmd.append('--strict-fp32')
                if args.run_name: cmd += ['--run-name',args.run_name]
                with (OUTPUT/'logs'/f'{method}_{phase}_n{n}_d{d}.log').open('a') as log:
                    try:
                        result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=600,env={**os.environ,'XLA_PYTHON_CLIENT_PREALLOCATE':'false'})
                    except subprocess.TimeoutExpired:
                        raise RuntimeError(f'Time budget exceeded: {method} {phase}')
                if result.returncode:
                    raise RuntimeError(f'Worker failed: {method} {phase}; inspect logs before restarting')
                if not can_resume(target,digest,reps,grad_path if phase=='backward' else None):
                    raise RuntimeError(f'Worker output verification failed: {target}')
                atomic_json(OUTPUT/'progress.json',{'method':method,'phase':phase,'n':n,'d':d,'state':'completed'})
    return 0

if __name__=='__main__':
    sys.exit(main())
