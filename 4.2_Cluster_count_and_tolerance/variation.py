import csv,glob,numpy as np
rows=list(csv.DictReader(open('trials.csv')))
for k in ['300','400','500','600','750','1000']:
    a={r['partition']:r['tag'] for r in rows if r['k']==k}
    z=[np.load(glob.glob('results/joint/'+i+'.npz')[0]) for i in a.values()]
    print(k,len(z),*[int(max((u!=v).sum() for u in ls for v in ls)) for ls in [[f[l] for f in z] for l in ('lx','ly')]])
