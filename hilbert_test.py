"""Alternative ordering for GB01. Also verify Hilbert adjacency on small grids."""
from analyze import *
from render import Renderer,prepare,cameras,metrics,reference
from codec import read,encode,decode,hilbert
from concurrent.futures import ProcessPoolExecutor
def validate():
    for bits in (1,2,3,4,5):
        x=np.indices((1<<bits,)*3).reshape(3,-1).T
        h=hilbert(x,bits)
        assert np.array_equal(np.sort(h),np.arange(len(x)))
        assert (np.abs(np.diff(x[h.argsort()],axis=0)).sum(1)==1).all()
def run(p):
    a=read('models/'+p.stem+'.ply')
    cams=list(cameras(a))
    r=Renderer()
    state=prepare(a)
    refs=[reference(r.render(state,c)) for c in cams]
    rows=[]
    b,i=encode(a,'morton',8,'uniform')
    attr=decode(b)[i.argsort(),3:]
    for m in M:
        raw,idx=encode(a,'hilbert',8,m)
        y=decode(raw)
        assert len(raw)==len(b) and np.array_equal(y[:,3:],attr[idx])
        state=prepare(y)
        for v,c in enumerate(cams):
            ps,ss=metrics(refs[v],r.render(state,c))
            rows.append([p.stem,m,v,len(raw),ps,ss])
    return rows
def table():
    with open('results/hilbert.tsv') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==360
    v=np.zeros((10,3))
    for i,p in enumerate(files):
        for j,m in enumerate(M):
            subset=[r for r in rows if (r['model'],r['mode'])==(p.stem,m)]
            assert sorted(int(r['view'])for r in subset)==list(range(12))
            assert all(int(r['bytes'])==get(c='bytes')[i] for r in subset)
            v[i,j]=np.mean([float(r['psnr']) for r in subset])
    print('Hilbert',v.mean(0),'P-L',np.mean(v[:,2]-v[:,1]),'KD-U minus H-P',get('kd')-v[:,2])
    assert list(np.where(get('kd')<v[:,2])[0])==[8]
    save('formathilbert',[[n]+[str(int(t)) for t in [get(c='n')[i],get(c='ply')[i],*[get(b=b,c='bytes')[i] for b in rates]]]+[f'{t:.2f}' for t in [get('control','attr',0)[i],*v[i]]] for i,n in enumerate(names)])
if __name__=='__main__':
    validate()
    with ProcessPoolExecutor(3) as ex,open('results/hilbert.tsv','w',newline='') as f:
        w=csv.writer(f,delimiter='\t')
        w.writerow('model mode view bytes psnr ssim'.split())
        for rs in ex.map(run,files):w.writerows(rs)
    table()
