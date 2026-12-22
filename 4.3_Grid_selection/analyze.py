from pathlib import Path
import csv,json,statistics as st,hashlib
from collections import defaultdict
import numpy as np
rows=[]
groups=defaultdict(list)
for d in Path('.').glob('results/joint'):
    for r in json.loads((d/'complete.json').read_text()):
        with np.load(d/(r['tag']+'.npz')) as z:
            r['partition']=hashlib.sha256(z['lx'].tobytes()+z['ly'].tobytes()).hexdigest() if r['k'] else ''
        rows.append(r)
        groups[r['full'],r['arm'],r['k'],r['tol'],r['algo']].append(r)
rows.sort(key=lambda r:int(r['tag']))
assert [int(r['tag']) for r in rows]==list(range(len(rows))) and len(groups)*3==len(rows)
def write(name,items):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def med(rr,key):return st.median(r[key] for r in rr)
def base(r):return groups[r['full'],'zero',0,None,'zero']
for r in rows:
    for key in ('cost','dual'):r[key+'_gap_pct']=100*(r[key]/med(base(r),key)-1)
    r['speedup_block']=next(b['whole_ms'] for b in base(r) if b['rep']==r['rep'])/r['whole_ms'] if r['passed'] else None
write('trials',rows)
summary=[]
for (ft,m,k,q,algo),rr in sorted(groups.items(),reverse=True):
    assert sorted(r['rep'] for r in rr)==[0,1,2]
    s=dict(full=ft,algorithm=algo,method=m,K=k,tolerance=q,passes=sum(r['passed'] for r in rr))
    for field in 'whole_ms init_ms fit_ms coarse_ms transfer_ms solver_ms checks_ms coarse_updates updates initial_error error cost dual cost_gap_pct dual_gap_pct'.split():
        s[field]=med(rr,field) if s['passes']==3 else None
    s.update(speedup=med(base(rr[0]),'whole_ms')/s['whole_ms'] if s['whole_ms'] else None,min_ms=min(r['whole_ms'] for r in rr),max_ms=max(r['whole_ms'] for r in rr),coarse_error=med(rr,'coarse_error') if k else None)
    summary.append(s)
write('summary',summary)
assert all(s['passes']==3 for s in summary)
cfg=json.load(open('config.json'))
lines=['# 2E · Porto grid refinement','','Times are seconds. Each cell is the median of three trials. Full marginal tolerance is 0.001 for the two sweeps. Columns show coarse marginal tolerance.']
selected=set()
for m in ['direct','soft']:
    lines+=['','## '+m.title()+' whole runtime','','| K | 0.0001 | 0.0002 | 0.0005 | 0.001 |','|---:|---:|---:|---:|---:|']
    subset=[s for s in summary if s['method']==m and s['full']==.001]
    best=min(subset,key=lambda s:s['whole_ms'])
    selected.update([(m,best['K'],best['tolerance']),(m,750,.0005)])
    for k in cfg['ks']:
        ss=sorted([s for s in subset if s['K']==k],key=lambda s:s['tolerance'])
        assert [s['tolerance'] for s in ss]==cfg['qs']
        lines.append(f'| {k} | '+' | '.join(format(s['whole_ms']/1000,'.4f') for s in ss)+' |')
assert selected=={(s['method'],s['K'],s['tolerance']) for s in summary if s['full']==.0001 and s['K']}
lines+=['','## Matched validation','','Each column uses its own median. Speedup divides matched zero-start median whole runtime by the corresponding median. Cost gaps use the transport cost component relative to matched zero start.','','| Full tol | Method | K | Coarse tol | Init | Solver | Checks | Whole | Updates | Speedup | Cost | Cost gap | Dual |','|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for s in summary:
    if s['K'] and (s['method'],s['K'],s['tolerance']) not in selected:continue
    lines.append(f"| {s['full']} | {s['method']} | {s['K'] or '—'} | {s['tolerance'] or '—'} | "+' | '.join(format(s[j]/1000,'.4f') for j in ('init_ms','solver_ms','checks_ms','whole_ms'))+f" | {s['updates']} | {s['speedup']:.2f}× | {s['cost']:.6f} | {s['cost_gap_pct']:+.4f}% | {s['dual']:.6f} |")
    print(s['method'],s['K'],s['tolerance'],s['full'],s['min_ms'],s['max_ms'])
Path('TABLES.md').write_text('\n'.join(lines)+'\n')
