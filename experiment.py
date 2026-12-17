"""Run the complete paired evaluation. Launch from the repository root."""
import csv,sys,time,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import zstandard as zstd
from codec import read,encode,decode,MODES,widths,B
from render import Renderer,prepare,cameras,reference,metrics

def run(file):
    start=time.time()
    name=file.stem
    assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads(Path('results/sources.json').read_text())[file.name]
    a=read(file)
    n=len(a)
    r=Renderer()
    print(name,r.device,flush=True)
    cams=list(cameras(a))
    scene=prepare(a)
    refs=[reference(r.render(scene,cam,check=i==0)) for i,cam in enumerate(cams)]
    rows=[]
    def evaluate(y,group,mode,b,size,entropy,rmse,sd):
        state=prepare(y)
        for i,cam in enumerate(cams):
            out=r.render(state,cam)
            x=refs[i][0]
            psnr,ssim=metrics(refs[i],out)
            mask=x.min(axis=2)<.98
            fg=-10*np.log10(np.mean((out[mask]-x[mask])**2,dtype='f8'))
            if i==2 and group=='morton' and b==8:
                np.save(f'tmp/{name}_{mode}.npy',out)
                if mode=='uniform': np.save(f'tmp/{name}_ref.npy',x)
            rows.append(dict(model=name,n=n,ply=file.stat().st_size,group=group,mode=mode,
                bits=3*b,bytes=size,zstd=entropy,rmse=rmse,block_sd=sd,view=i,psnr=psnr,ssim=ssim,foreground=fg))
        print(name,group,mode,b,round(np.mean([p['psnr'] for p in rows[-12:]]),3),round(time.time()-start,1),flush=True)
    z=zstd.ZstdCompressor(level=5)
    sizes={}
    for group in ['morton','kd']:
        for b in [8,6,10]:
            for mode in MODES:
                buf,ids=encode(a,group,b,mode)
                assert len(buf)==sizes.setdefault(b,len(buf))
                y=decode(buf)
                if not rows:
                    control=y[ids.argsort()].copy()
                    control[:,:3]=a[:,:3]
                    evaluate(control,'control','attr',0,0,0,0,0)
                assert np.array_equal(y[:,3:],control[ids,3:])
                rms=np.sqrt(np.mean(np.sum((y[:,:3].astype('f8')-a[ids,:3])**2,1)))/np.linalg.norm(np.ptp(a[:,:3],axis=0))
                bounds=np.frombuffer(buf,'<f4',6*((n+B-1)//B),458).reshape(-1,2,3)
                w=widths(bounds,b,mode)
                assert w.sum()==w.size*b
                evaluate(y,group,mode,b,len(buf),len(z.compress(buf)),rms,w.sum(1).std())
    with open(f'results/{name}.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
if __name__=='__main__':
    Path('tmp').mkdir(exist_ok=True)
    files=sorted(Path('models').glob('*.ply'))
    if len(sys.argv)>1: files=[p for p in files if p.stem in sys.argv[1:]]
    else: assert len(files)==10
    with ProcessPoolExecutor(3) as ex: list(ex.map(run,files))
