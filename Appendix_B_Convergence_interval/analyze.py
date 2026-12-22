from pathlib import Path
import hashlib,json,csv,statistics as st,sys
import numpy as np
out=Path('.')
rows=[]; tests=[]
for seed,item in json.loads((out/'frozen.json').read_text()).items():
    assert hashlib.sha256((out/f'inputs/{seed}.npz').read_bytes()).hexdigest()==item['sha256']
    d=out/'results'/seed
    group=json.loads((d/'complete.json').read_text())
    assert len(group)==48 and len(set(r['tag'] for r in group))==48
    cases=json.loads((d/'equivalence.json').read_text())
    assert len(cases)==32
    tests+=cases
    with np.load(d/'initial.npz') as init:
        assert len(init.files)==8 and all(np.isfinite(init[k]).all() for k in init)
    for r in group:
        p=d/r['tag']
        saved=json.loads(p.with_suffix('.json').read_text())
        assert saved['summary']==r
        h=saved['history']
        k=r['interval']
        assert [x['updates'] for x in h]==list(range(k if r['stage']=='coarse' else 0,r['updates']+1,k))
        assert all(x['max_relative_l1']>.001 for x in h[:-1]) and h[-1]['max_relative_l1']<=.001
        assert abs(r['wall_ms']-r['solver_ms']-r['checks_ms'])<1e-6
        with np.load(p.with_suffix('.npz')) as z:
            assert all(z[key].shape==((100,) if r['stage']=='coarse' else (10000,)) and np.isfinite(z[key]).all() for key in ('f','g'))
    rows+=group
assert len(rows)==144
print(len(tests),'comparisons, max potential and error delta',*[max(t[k] for t in tests) for k in ('potential_delta','error_delta')])
for k in ['max_relative_l1','transport_cost_relative_difference','dual_objective_relative_difference']:
    print(k,max(r[k] for r in rows if r['stage']!='coarse'))
def write(name,data):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)));w.writeheader();w.writerows(data)
write('trials',rows)
stats=[];summary=[]
for s in ('coarse','zero','direct','soft'):
    for k in (4,8,12,24):
        data=[]
        for seed in ('499501','499502','499503'):
            g=[r for r in rows if r['seed']==seed and r['stage']==s and r['interval']==k]
            assert len(g)==3 and len(set(r['updates'] for r in g))==1
            m={key:st.median(r[key] for r in g) for key in ['updates','checks','solver_ms','checks_ms','wall_ms','max_relative_l1']}
            data.append(m)
            stats.append(dict(stage=s,interval=k,seed=seed,**m))
        t=dict(stage=s,interval=k,**{key:st.median(r[key] for r in data) for key in m})
        summary.append(t)
        print(s,k,'/'.join(str(r['updates']) for r in data),*[round(t[key],2) for key in ['solver_ms','checks_ms','wall_ms']], [round(r['wall_ms'],2) for r in data])
write('dataset_medians',stats);write('summary',summary)
