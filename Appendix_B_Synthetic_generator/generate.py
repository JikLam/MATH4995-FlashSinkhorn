"""Generate independent source and target clouds. Run in a fresh study directory."""
import hashlib, json, platform, sys
from pathlib import Path
import numpy as np

cfg=json.loads(Path('config.json').read_text())
out=Path('inputs')
out.mkdir()
print(sys.version, platform.platform(), np.__version__)
d=cfg['features']
sizes=sorted(cfg['sizes'])
N=max(sizes)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def cloud(seed,side,g):
    def stream(role):
        return np.random.default_rng([seed,side,g,role])
    if not g:
        return {'points':stream(0).random((N,d),dtype=np.float32)}
    centers=stream(1).random((g,d),dtype=np.float32)
    p=stream(2).dirichlet(np.ones(g))
    labels=np.r_[np.arange(g),stream(3).choice(g,N-g,p=p)]
    # Keep every centre once as in Study 25. Shuffle within size increments.
    noise=stream(4).standard_normal((N,d)).astype('f4')
    noise[:g]=0
    order=np.arange(N)
    rng=stream(5)
    for lo,hi in zip([0]+sizes,sizes):
        rng.shuffle(order[lo:hi])
    labels,noise=labels[order],noise[order]
    points=centers[labels]+np.float32(cfg['sigma'])*noise
    return dict(points=points,centers=centers,probabilities=p,labels=labels,noise=noise)

records=[]
for seed in cfg['seeds']:
    for g in [0]+cfg['groups']:
        clouds=[cloud(seed,s,g) for s in range(2)]
        for n in sizes:
            arrays={}
            row=dict(seed=seed,n=n,groups=g)
            for key,side,a in zip('xy',['source','target'],clouds):
                x=arrays[key]=a['points'][:n]
                assert x.shape==(n,d) and np.isfinite(x).all()
                if g:
                    lab=a['labels'][:n]
                    counts=np.bincount(lab,minlength=g)
                    assert counts.sum()==n and counts.min()>0 and counts.max()>counts.min()
                    for name,v in [('labels',lab),('cluster_counts',counts),('centers',a['centers']),
                                   ('probabilities',a['probabilities']),('noise',a['noise'][:n])]:
                        arrays[side+'_'+name]=v
                    row[side]=[int(counts.min()),int(counts.max())]
                else:
                    assert x.min()>=0 and x.max()<1
            assert not np.array_equal(arrays['x'],arrays['y'])
            path=out/f'seed{seed}_g{g}_n{n}.npz'
            np.savez(path,**arrays)
            with np.load(path) as saved:
                assert all(np.array_equal(saved[k],v) for k,v in arrays.items())
            row.update(file=str(path),sha256=sha(path))
            records.append(row)
            print(path,row.get('source'),row.get('target'),flush=True)
Path('manifest.json').write_text(json.dumps(dict(code=sha('generate.py'),config=sha('config.json'),datasets=records),indent=2))
