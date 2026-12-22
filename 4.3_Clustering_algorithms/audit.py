import numpy as np, json,glob
from pathlib import Path
d=Path(glob.glob('results/joint')[0])
p=np.load('inputs/porto.npz')
widths=json.load(open('grid.json'))
empty=[];counts={}
for r in json.loads((d/'complete.json').read_text()):
    if not r['k']:continue
    z=np.load(d/(r['tag']+'.npz'))
    meta=json.loads((d/(r['tag']+'.json')).read_text())['meta']
    for side,field,key,center in [('x','source','lx','U'),('y','target','ly','V')]:
        x=p[side].astype('f').astype('d')
        labels=z[key]
        u=np.stack([np.bincount(labels,weights=v)/np.bincount(labels) for v in x.T],axis=1)
        assert np.max(abs(u-z[center]))<1e-9
        if r['algo']=='grid':
            c=np.floor((x+[12,8])/widths[str(r['k'])+side])
            assert np.array_equal(np.unique(c[:,0]*10000+c[:,1],return_inverse=True)[1],labels)
        if r['algo']=='mini':empty.append(meta[field]['empty'])
    counts.setdefault((r['algo'],r['k']),set()).add(z['lx'].tobytes()+z['ly'].tobytes())
print('Checked centroids and grid assignments. Mini empty repairs',sum(empty))
print('Distinct assignments',[(k,len(v)) for k,v in counts.items()])
