import numpy as np,json
data=np.load('inputs/porto.npz')
out={}
for k in json.load(open("config.json"))["ks"]:
 for side in 'xy':
    z=data[side].astype('f').astype('d')+[12,8]
    def count(w,offset=0):
        u,v=np.floor(z/w+offset).astype(int).T
        return len(np.unique(u*10000+v))
    results=[(abs(count(w/1000)-k),w/1000) for w in range(200,1001)]
    _,w=min(results)
    for j in range(2000):
        width=w+(-1)**j*((j+1)//2)*.00001
        if count(width)==k:break
    print(k,side,width,count(width))
    assert count(width)==k
    out[str(k)+side]=width
json.dump(out,open('grid.json','w'),indent=2)
