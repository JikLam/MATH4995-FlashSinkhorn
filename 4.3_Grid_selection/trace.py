import csv,json,statistics,glob
from pathlib import Path
d=Path(glob.glob('results/joint')[0])
rows=json.loads((d/'complete.json').read_text())
with open('trajectory.csv','w') as f:
 w=csv.writer(f);w.writerow(['K','coarse_tol','updates','median_error'])
 for k in [750,900]:
    h=[json.loads((d/(r['tag']+'.json')).read_text())['history'] for r in rows if r['arm']=='soft' and r['full']==.0001 and r['k']==k]
    for pts in zip(*h):
        n=pts[0][0];v=statistics.median(max(x[1:3]) for x in pts)
        w.writerow([k,.0005 if k==750 else .001,n,v])
        if n in [0,24,48,96,192,288,480]:print(k,n,v)
