from pathlib import Path
import numpy as np,json,hashlib,csv,statistics as st
root=Path('.')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
config=json.loads((root/'config.json').read_text())
seeds=json.loads((root/'frozen.json').read_text())
jobs=[('zero',None)]+[(s,t) for s in ['direct','soft'] for t in config['tolerances']]
rows=[];tests=[]
for seed,item in seeds.items():
    assert sha(root/f'inputs/{seed}.npz')==item['sha256']
    base=root/'results'/seed
    records=json.loads((base/'complete.json').read_text())
    assert len(records)==39 and {(r['stage'],r['tolerance'],r['rep']) for r in records}=={(s,t,i) for s,t in jobs for i in range(3)}
    tests.extend(json.loads((base/'equivalence.json').read_text()))
    for r in records+[json.loads(p.read_text())['summary'] for p in base.glob('-1_*.json')]:
        saved=json.loads((base/(r['tag']+'.json')).read_text())
        assert saved['summary']==r
        for name,start,tol,count in [('history',0,.001,r['updates']),('coarse_history',24,r['tolerance'],r['coarse_updates'])]:
            h=saved[name]
            assert [x['updates'] for x in h]==list(range(start,count+1,24))
            if h:assert all(x['max_relative_l1']>tol for x in h[:-1]) and h[-1]['max_relative_l1']<=tol
        assert abs(r['whole_ms']-r['init_solver_ms']-r['checks_ms']-r['remaining_ms'])<1e-6
        with np.load(base/(r['tag']+'.npz')) as z:
            assert all(np.isfinite(z[k]).all() for k in z.files)
            assert all(z[k].shape==(10000,) for k in ['f','g','f0','g0'])
            if r['stage']!='zero':
                for l,w in [('lx','A'),('ly','B')]:assert np.allclose(np.bincount(z[l])/10000,z[w])
                if r['stage']=='direct':
                    assert np.allclose(z['F'][z['lx']],z['f0']) and np.allclose(z['G'][z['ly']],z['g0'])
    rows+=records
    print(seed,'label variants',len({r['labels'] for r in records if 'labels' in r}))
assert len(tests)==12 and len(rows)==117
print(len(tests),'equivalence tests',max(r['potential_delta'] for r in tests),max(r['error_delta'] for r in tests))
for k in ['max_relative_l1','transport_cost_relative_difference','dual_objective_relative_difference']:print(k,max(r[k] for r in rows))
def write(name,items):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in items for k in r)));w.writeheader();w.writerows(items)
write('trials',rows)
metrics='fit_ms coarse_ms transfer_ms init_ms coarse_updates updates solver_ms checks_ms remaining_ms init_solver_ms whole_ms max_relative_l1 transport_cost_relative_difference dual_objective_relative_difference'.split()
by=[];summary=[]
for s,t in jobs:
    group=[]
    for seed in seeds:
        a=[r for r in rows if (r['seed'],r['stage'],r['tolerance'])==(seed,s,t)]
        m={k:st.median(r[k] for r in a) for k in metrics}
        group.append(m)
        by.append(dict(seed=seed,method=s,tolerance=t,**m,min_ms=min(x['whole_ms'] for x in a),max_ms=max(x['whole_ms'] for x in a)))
        if len({(r['updates'],r['coarse_updates']) for r in a})>1:print('variable',seed,s,t)
    med={k:st.median(r[k] for r in group) for k in metrics}
    summary.append(dict(method=s,tolerance=t,**med,mean_of_medians_ms=st.mean(x['whole_ms'] for x in group)))
    print(s,t,*[round(med[k],2) for k in ('init_ms','solver_ms','init_solver_ms','whole_ms')],*[('/'.join(str(round(x[k],1)) for x in group)) for k in ('coarse_updates','updates','whole_ms')])
write('dataset_medians',by);write('summary',summary)
