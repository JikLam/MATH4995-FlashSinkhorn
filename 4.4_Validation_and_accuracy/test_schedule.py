"""Execute the copied solver loop with scalar stand-ins, no GPU or benchmark."""
import ast,hashlib,json
from pathlib import Path
for seed,item in json.load(open('frozen.json')).items():
    assert hashlib.sha256(Path(f'inputs/{seed}.npz').read_bytes()).hexdigest()==item['sha256']
class Point(float):
    shape=(1,1)
    def float(self):return self
    def contiguous(self):return self
    def __pow__(self,n):return Point(float(self)**n)
    def sum(self,dim):return float(self)
def fake(x,y,f,g,*args,alpha,**kwargs):
    weights.append(alpha)
    return f+alpha,g+alpha
env=dict(log_weights=lambda x:x,dampening=lambda *args:1,flashsinkhorn_symmetric_step=fake)
path=Path('source/torch-ext/flash_sinkhorn/sinkhorn_solvers.py')
fn=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='sinkhorn_flashstyle_symmetric')
exec('from __future__ import annotations\n'+ast.unparse(fn),env)
for interval in (4,8,12,24):
    weights=[];seen=[]
    def check(n,f,g):
        seen.append(n)
        assert f==g==1+(n-1)*.5
        return n>=25
    f,g,n=env[fn.name](Point(1),Point(2),1,1,f_init=Point(0),g_init=Point(0),eps=.1,n_iters=95,use_epsilon_scaling=False,last_extrapolation=False,return_n_iters=True,check_every=interval,marginal_check=check)
    assert n==((25+interval-1)//interval)*interval
    assert weights==[1.]+[.5]*(n-1) and seen==list(range(interval,n+1,interval))
    print('interval',interval,'checks',seen,'one initial full-weight update, passed')
