import zipfile as z, csv, numpy as np, json, io, shutil, re, sys, platform
from pathlib import Path
from collections import Counter
import hashlib
excluded={r['trip_id'] for r in csv.DictReader(open('../3.1_Porto_sampling/trips.csv'))}
for file in Path('../4.4_Validation_and_accuracy/samples').glob('S*.csv'):
    excluded.update(r['trip_id'] for r in csv.DictReader(file.open()))
assert len(excluded)==210000
counts=Counter()
seed=499526
N=100000
# Uniform reservoir sample of eligible training rows. Preserve trip pairing.
rng=np.random.default_rng(seed)
sample=[]
def xy(lon,lat):
    return ((lon+8.61)*111.32*np.cos(np.radians(41.15)),(lat-41.15)*111.1)
csv.field_size_limit(20000000)
with z.ZipFile('../3.1_Porto_sampling/train.csv.zip') as tr:
    name,=[n for n in tr.namelist() if n.endswith('train.csv')]
    with io.TextIOWrapper(tr.open(name),encoding='utf-8-sig',newline='') as src:
        reader=csv.reader(src)
        header=next(reader); print(header,flush=True)
        tid,missing,poly,ts,call=[header.index(k) for k in ['TRIP_ID','MISSING_DATA','POLYLINE','TIMESTAMP','CALL_TYPE']]
        for row in reader:
            counts['rows']+=1
            if row[tid] in excluded:
                counts['excluded']+=1;continue
            if row[missing].lower()!='false':
                counts['missing']+=1;continue
            p=row[poly].strip()[1:-1]
            if p.count('[')<2:
                counts['short']+=1;continue
            try:
                a,b=map(float,p[p.index('[')+1:p.index(']')].split(','))
                c,d=map(float,p[p.rindex('[')+1:p.rindex(']')].split(','))
            except ValueError:
                counts['malformed']+=1;continue
            x,y=xy(a,b);u,v=xy(c,d)
            if not (-12<=x<12 and -8<=y<16 and -12<=u<12 and -8<=v<16):
                counts['outside']+=1;continue
            counts['eligible']+=1
            n=counts['eligible']
            j=n-1 if n<=N else int(rng.integers(n))
            if j<N:
                r=(row[tid],row[ts],row[call],a,b,c,d,x,y,u,v)
                if n<=N:sample.append(r)
                else:sample[j]=r
assert len(sample)==N and len({r[0] for r in sample})==N
rng.shuffle(sample)
print(counts)
manifest={}
widths=json.load(open('grid.json'))
for size in json.load(open('config.json'))['N']:
    key=str(size)
    rows=sample[:size]
    with open('samples/'+key+'.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('trip_id timestamp call_type start_lon start_lat end_lon end_lat start_east_km start_north_km end_east_km end_north_km'.split());w.writerows(rows)
    arr=np.array([r[-4:] for r in rows])
    path=Path('inputs/'+key+'.npz')
    np.savez(path,x=arr[:,:2],y=arr[:,2:])
    sizes={}
    for k in [750,800,900]:
        for side,u in zip('xy',[arr[:,:2],arr[:,2:]]):
            cells=np.floor((u.astype('f').astype('d')+[12,8])/widths[str(k)+side])
            sizes[str(k)+side]=len(np.unique(cells[:,0]*10000+cells[:,1]))
    manifest[key]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),cells=sizes)
    print(key,sizes)
Path('frozen.json').write_text(json.dumps(manifest,indent=2))
Path('selection.json').write_text(json.dumps(dict(counts=counts,seed=seed,selected=N,python=platform.python_version(),numpy=np.__version__),indent=2))
