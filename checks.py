"""Verify diagnostics, recompute main comparisons and test codec corner cases."""
from analyze import *
from codec import read,encode,decode,widths
from collections import defaultdict
for n in (1,255,256,257,801):
    a=np.random.default_rng(1).normal(size=(n,59)).astype('f4')
    a[:,2]=0
    for b in (2,6,8,10,16):
        sizes=set()
        for g,m in product(G,M):
            raw,i=encode(a,g,b,m)
            sizes.add(len(raw))
            y=decode(raw)
            assert np.isfinite(y).all() and np.all(y[:,2]==0)
            assert np.all(np.abs(y[:,3:]-a[i,3:])<=np.ptp(a[:,3:],0)/510+1e-6)
            k=(n+255)//256
            bounds=np.frombuffer(raw,'<f4',6*k,458).reshape(k,2,3)
            w=widths(bounds,b,m)
            assert w.sum()==3*b*k
            h=(bounds[:,1]-bounds[:,0])/((1<<w)-1)
            assert np.all(np.abs(y[:,:3]-a[i,:3])<=np.repeat(h,256,axis=0)[:n]/2+1e-6)
        assert len(sizes)==1
print('codec tests passed')
rows=[]
for f in files:
    a=read(Path('models')/(f.stem+'.ply'))
    for g,m,b in keys[:-1]:
        stream,_=encode(a,g,b//3,m)
        assert len(stream)==get(g,m,b,'bytes')[files.index(f)]
    with f.open() as h: rows.extend(list(csv.DictReader(h)))
lookup={(r['model'],r['group'],r['mode'],int(r['view'])):float(r['psnr']) for r in rows if int(r['bits'])==24}
for label in ['resolution','order']:
    with open('results/'+label+'.tsv') as f: tab=list(csv.DictReader(f,delimiter='\t'))
    vals=defaultdict(list)
    assert len(tab)==(360 if label=='resolution' else 720)
    for row in tab:
        k=(row['model'],row['group'],row['mode'],int(row['view']))
        ref=lookup[k]
        v=float(row['psnr'])
        width=int(row.get('width',512))
        if width==512 and label=='resolution': assert abs(v-ref)<1e-4
        vals[width,k[1],k[2]].append([v,float(row['ssim']),ref,*[float(row.get(key,0)) for key in ['top10','median','p95']]])
    arr={k:np.mean(v,axis=0) for k,v in vals.items()}
    print(label)
    for k,v in arr.items(): print(k,v.round(6))
    for w,g in product(([256,512,1024] if label=='resolution' else [512]),G):
        print(g,w,'delta',arr[w,g,'pooled'][0]-arr[w,g,'uniform'][0])
print('source bytes, total bytes, reduction, compression factor')
src=get(c='ply').sum()
for b in rates:
    raw=get(b=b,c='bytes').sum()
    print(b,src,raw,1-raw/src,src/raw)
print('all checks passed')
