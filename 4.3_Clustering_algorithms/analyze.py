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
assert [int(r['tag']) for r in rows]==list(range(60)) and len(groups)==20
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
lines=['# Experiment 2D · Porto Taxi','','Medians across three timing repetitions. Times in seconds. Each column is calculated independently. Speedup divides matched zero-start median whole time by each whole time. Cost gap compares the unregularized transport cost component against that same baseline.']
for ft in [.001,.0001]:
    lines+=['',f'## Full marginal tolerance {ft}','','| Transfer | K | Clustering | Fit | Coarse | Transfer time | Init | Full updates | Solver | Checks | Whole | Speedup | Cost gap |','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in sorted([r for r in summary if r['full']==ft],key=lambda s:(s['K'],s['method'],s['algorithm'])):
        assert s['passes']==3
        lines.append(f"| {s['method']} | {s['K'] or '—'} | {s['algorithm']} | "+' | '.join(format(s[j]/1000,'.4f') for j in ('fit_ms','coarse_ms','transfer_ms','init_ms'))+f" | {s['updates']} | "+' | '.join(format(s[j]/1000,'.4f') for j in ('solver_ms','checks_ms','whole_ms'))+f" | {s['speedup']:.2f}× | {s['cost_gap_pct']:+.4f}% |")
Path('TABLES.md').write_text('\n'.join(lines)+'\n')
print('passes',sum(r['passed'] for r in rows))
print('maximum absolute dual gap %',max(abs(r['dual_gap_pct']) for r in rows))
