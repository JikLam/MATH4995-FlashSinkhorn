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
assert len(rows)==90 and all(s['passes']==3 for s in summary)
methods=['Zero','Grid direct 800','Grid soft 900','Grid soft 750','K-means++ soft 500']
lines=['# Experiment 2G · Porto scalability','','Three timing repetitions per size. Whole runtimes include initialization, the full solver, full checks and overhead. Each speedup uses the zero-start median at the same size. The full marginal tolerance is 0.001.']
ordered=[]
for n in cfg['N']:
    for arm,name in zip(cfg['arms'],methods):
        s,=[v for v in summary if int(v['sample'])==n and [v['method'],v['K'],v['tolerance'],v['algorithm']]==arm]
        s['label']=name
        s['init_share_pct']=100*s['init_ms']/s['whole_ms']
        ordered.append(s)
write('summary',ordered)
for field,title,fmt in [('whole_ms','Median whole runtime in seconds','.3f'),('speedup','Speedup over zero start','.2f'),('updates','Full updates','d'),('init_share_pct','Initialization as a percentage of whole runtime','.2f'),('cost_gap_pct','Signed transport cost difference from zero start (%)','+.4f')]:
    lines+=['','## '+title,'','| Points per side | '+' | '.join(methods)+' |','|---:|---:|---:|---:|---:|---:|']
    for n in cfg['N']:
        lines.append('| '+str(n)+' | '+' | '.join(format(s[field]/1000 if field=='whole_ms' else s[field],fmt) for s in ordered if int(s['sample'])==n)+' |')
lines+=['','## Occupied grid cells','','Pickup / drop-off counts. Grid names refer to cell counts in the original calibration sample.','','| Points per side | 750 | 800 | 900 |','|---:|---:|---:|---:|']
for key,item in json.load(open('frozen.json')).items():
    c=item['cells']
    lines.append('| '+key+' | '+' | '.join(str(c[str(k)+'x'])+' / '+str(c[str(k)+'y']) for k in [750,800,900])+' |')
Path('TABLES.md').write_text('\n'.join(lines)+'\n')
