from pathlib import Path
import json,hashlib,csv,statistics as st
import numpy as np
import sys
root=Path('.')
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
cfg=load(root/'config.json')
v=load(root/'results/validation.json')
assert len(v)==6 and all(max(r['relative_plan_l1'],r['scaled_l1'])<.01 for r in v)
print('Dense and scaling maximum',max(r['relative_plan_l1'] for r in v),max(r['scaled_l1'] for r in v))
scale=load(root/'results/scaling.json')
assert len(scale)==6 and all(r['n']==35000 and r['updates']==48 and r['check_delta']<1e-8 for r in scale)
print('35K max relative L1 scaling discrepancy',max(r['relative_plan_l1'] for r in scale))
a=np.load(root/'inputs/porto.npz')
assert a['x'].shape==a['y'].shape==(35000,2)
assert sha(root/'inputs/porto.npz')==load(root/'frozen.json')['porto']['sha256']
records=[];summary=[]
for e in cfg['epsilon']:
    folder=root/'results'/str(e)
    data=load(folder/'complete.json')
    assert [r['tag'] for r in data]==['rep0','rep1','rep2','strict']
    for tag in ('warm','rep0','rep1','rep2','strict'):
        raw=load(folder/(tag+'.json'));r=raw['summary'];h=raw['history']
        assert r['eps']==e and r['n_points']==35000 and r['recheck_delta']<1e-8
        assert r['tol']==(cfg['strict'] if tag=='strict' else cfg['tol'])
        if r['status']=='cap':assert r['updates']==r['cap']
        if r['status']=='time':assert r['whole_ms']>=1000*cfg['seconds' if tag!='strict' else 'reference_seconds']
        if tag!='warm':assert r in data
        assert [a[0] for a in h]==list(range(0,r['updates']+1,24))
        assert all(max(a[1:3])>r['tol'] for a in h[:-1])
        assert max(h[-1][1:3])==r['error'] and (r['error']<=r['tol'])==(r['status']=='pass')
        assert abs(r['whole_ms']-r['init_ms']-r['solver_ms']-r['checks_ms'])<1e-6
        with np.load(folder/(tag+'.npz')) as z:
            assert all(z[k].shape==(35000,) and np.isfinite(z[k]).all() for k in ['f','g'])
    for r in data:
        shares=r.pop('shares')
        assert sorted(shares)==shares
        r.update(dict(zip(['within_250m','within_500m','within_1km','within_2km'],shares)))
        records.append(r)
    ref=data[-1];rep=data[:3]
    m={k:st.median(r[k] for r in rep) for k in rep[0] if k not in ('tag','status')}
    m['passes']=sum(r['status']=='pass' for r in rep)
    m.update(strict_error=ref['error'],strict_status=ref['status'],strict_updates=ref['updates'],strict_cost=ref['cost'])
    if ref['status']=='pass' and m['passes']==3:m['relative_cost_gap']=abs(m['cost']/ref['cost']-1)
    summary.append(m)
    print(e,m['passes'],*[round(m[k],7) for k in ['updates','error','solver_ms','checks_ms','whole_ms','cost','within_250m','within_500m','within_1km','within_2km','strict_error','strict_updates','strict_cost']],ref['status'])
for name,rows in [('trials',records),('summary',summary),('validation',v),('scaling_35k',scale)]:
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
