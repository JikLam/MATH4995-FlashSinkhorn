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
        groups[r['full'],r['arm'],r['k'],r['tol']].append(r)
rows.sort(key=lambda r:int(r['tag']))
assert [int(r['tag']) for r in rows]==list(range(201)) and len(groups)==67
def write(name,items):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def med(rr,key):return st.median(r[key] for r in rr)
def base(r):return groups[r['full'],'zero',0,None]
for r in rows:
    for key in ('cost','dual'):r[key+'_gap_pct']=100*(r[key]/med(base(r),key)-1)
    r['speedup_block']=next(b['whole_ms'] for b in base(r) if b['rep']==r['rep'])/r['whole_ms'] if r['passed'] else None
write('trials',rows)
summary=[]
for (ft,m,k,q),rr in sorted(groups.items(),reverse=True):
    assert sorted(r['rep'] for r in rr)==[0,1,2]
    s=dict(full=ft,method=m,K=k,tolerance=q,passes=sum(r['passed'] for r in rr))
    for field in 'whole_ms init_ms fit_ms coarse_ms transfer_ms solver_ms checks_ms coarse_updates updates initial_error error cost dual cost_gap_pct dual_gap_pct'.split():
        s[field]=med(rr,field) if s['passes']==3 else None
    s.update(speedup=med(base(rr[0]),'whole_ms')/s['whole_ms'] if s['whole_ms'] else None,min_ms=min(r['whole_ms'] for r in rr),max_ms=max(r['whole_ms'] for r in rr),coarse_error=med(rr,'coarse_error') if k else None)
    summary.append(s)
write('summary',summary)
cfg=json.load(open('config.json'))
lines=['# Experiment 2C · Porto 35K','','Median whole runtime in seconds across three repetitions. Columns are coarse marginal tolerances. Full tolerance is 0.001. A dash means fewer than three successful trials.']
for m in ['direct','soft']:
    lines+=['','## '+m.title()+' transfer','','| K | 0.00001 | 0.00005 | 0.0001 | 0.0002 | 0.0005 |','|---:|---:|---:|---:|---:|---:|']
    for k in cfg['ks']:
        ss=sorted([s for s in summary if s['method']==m and s['K']==k and s['full']==.001],key=lambda s:s['tolerance'])
        lines.append(f'| {k} | '+' | '.join(format(s['whole_ms']/1000,'.3f') if s['whole_ms'] else '—' for s in ss)+' |')
    for s in sorted([s for s in summary if s['method']==m and s['full']==.001 and s['whole_ms']],key=lambda s:s['whole_ms'])[:3]:
        print(m,*[s[k] for k in ['K','tolerance','whole_ms','init_ms','solver_ms','checks_ms','updates','speedup','min_ms','max_ms','cost_gap_pct']])
lines+=['','## Matched accuracy comparison','','K = 500, coarse tolerance 0.0001 for both warm starts. Times in seconds. Columns are independent medians. Gaps are relative to zero at the same full tolerance.','','| Full tol | Method | Updates | Init | Solver | Checks | Whole | Speedup | Cost | Cost gap | Dual |','|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for s in summary:
    if not s['K'] or (s['K']==500 and s['tolerance']==.0001):
        lines.append(f"| {s['full']} | {s['method']} | {s['updates']} | "+' | '.join(format(s[j]/1000,'.4f') for j in ('init_ms','solver_ms','checks_ms','whole_ms'))+f" | {s['speedup']:.2f}× | {s['cost']:.6f} | {s['cost_gap_pct']:+.4f}% | {s['dual']:.6f} |")
Path('TABLES.md').write_text('\n'.join(lines)+'\n')
print('passed',sum(r['passed'] for r in rows))
for k in cfg['ks']:print(k,len({r['partition'] for r in rows if r['k']==k}))
