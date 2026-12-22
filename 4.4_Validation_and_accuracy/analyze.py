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
        groups[r['sample'],r['full'],r['arm'],r['k'],r['tol'],r['algo']].append(r)
rows.sort(key=lambda r:int(r['tag']))
assert [int(r['tag']) for r in rows]==list(range(len(rows))) and len(groups)*3==len(rows)
def write(name,items):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def med(rr,key):return st.median(r[key] for r in rr)
def base(r):return groups[r['sample'],r['full'],'zero',0,None,'zero']
for r in rows:
    for key in ('cost','dual'):r[key+'_gap_pct']=100*(r[key]/med(base(r),key)-1)
    r['speedup_block']=next(b['whole_ms'] for b in base(r) if b['rep']==r['rep'])/r['whole_ms'] if r['passed'] else None
write('trials',rows)
summary=[]
for (sample,ft,m,k,q,algo),rr in sorted(groups.items(),reverse=True):
    assert sorted(r['rep'] for r in rr)==[0,1,2]
    s=dict(sample=sample,nx=rr[0]["nx"],ny=rr[0]["ny"],full=ft,algorithm=algo,method=m,K=k,tolerance=q,passes=sum(r['passed'] for r in rr))
    for field in 'whole_ms init_ms fit_ms coarse_ms transfer_ms solver_ms checks_ms coarse_updates updates initial_error error cost dual cost_gap_pct dual_gap_pct'.split():
        s[field]=med(rr,field) if s['passes']==3 else None
    s.update(speedup=med(base(rr[0]),'whole_ms')/s['whole_ms'] if s['whole_ms'] else None,min_ms=min(r['whole_ms'] for r in rr),max_ms=max(r['whole_ms'] for r in rr),coarse_error=med(rr,'coarse_error') if k else None)
    summary.append(s)
write('summary',summary)
assert all(s['passes']==3 for s in summary)
cfg=json.load(open('config.json'))
assert len(rows)==150
lines=['# Experiment 2F · Held-out Porto trips','','Each sample contains 35,000 pickups and 35,000 drop-offs. Grid labels refer to the tuning sample. Each entry uses the median of three timed trials within each sample. Overall speedups use the median of five paired ratios. All times below are seconds.']
out=[]
for ft in [.001,.0001]:
    lines+=['',f'## Full marginal tolerance {ft}','','| Method | S1 | S2 | S3 | S4 | S5 | Median whole | Median speedup | Speedup range | Max abs. cost gap |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (m,k,q,algo),name in zip(cfg['arms'],['Zero','Grid direct 800','Grid soft 900','Grid soft 750','K-means++ soft 500']):
        ss=sorted([s for s in summary if (s['full'],s['method'],s['K'])==(ft,m,k)],key=lambda s:s['sample'])
        assert len(ss)==5
        speeds=[s['speedup'] for s in ss]
        v=dict(full=ft,method=name,coarse=q,median_speedup=st.median(speeds),slowest=min(speeds),fastest=max(speeds),wins=sum(x>1 for x in speeds),max_abs_cost_gap_pct=max(abs(s['cost_gap_pct']) for s in ss),max_abs_dual_gap_pct=max(abs(s['dual_gap_pct']) for s in ss))
        for key in ['whole_ms','init_ms','solver_ms','checks_ms','updates','fit_ms','coarse_ms','transfer_ms']:v[key]=med(ss,key)
        out.append(v)
        lines.append('| '+name+' | '+' | '.join(format(s['whole_ms']/1000,'.3f') for s in ss)+f" | {v['whole_ms']/1000:.3f} | {v['median_speedup']:.2f}× | {min(speeds):.2f}–{max(speeds):.2f}× | {v['max_abs_cost_gap_pct']:.4f}% |")
write('aggregate',out)
lines+=['','## Occupied cells by preset','','Each pair lists pickups / drop-offs.','','| Sample | 750 | 800 | 900 |','|---|---|---|---|']
for key,item in json.load(open('frozen.json')).items():
    c=item['cells']
    lines.append('| '+key+' | '+' | '.join(str(c[str(k)+'x'])+' / '+str(c[str(k)+'y']) for k in [750,800,900])+' |')
Path('TABLES.md').write_text('\n'.join(lines)+'\n')
