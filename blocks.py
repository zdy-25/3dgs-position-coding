"""Post hoc sensitivity to the number of centers in a quantization block."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,json,hashlib
import numpy as np
from codec import read,encode,decode
from render import Renderer,cameras,prepare,metrics,reference

def run(p):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(Path('results/sources.json').read_text())[p.name]
    r=Renderer()
    a=read(p)
    cams=list(cameras(a))
    src=prepare(a)
    refs=[reference(r.render(src,cam)) for cam in cams]
    with open(f'results/{p.stem}.csv') as file:
        check={(d['group'],d['mode'],int(d['view'])):d for d in csv.DictReader(file) if d['bits']=='24'}
    rows=[]
    for case in [256,64,128,512,1024,'matched']:
        matched=case=='matched'
        size=64 if matched else case
        for g in ['morton','kd']:
            for m in ['uniform','pooled']:
                if matched and m=='uniform': continue
                buf,ids=encode(a,g,8,m,size,matched)
                y=decode(buf)
                assert len(y)==len(a)
                budget=256 if matched else size
                assert len(buf)==458+56*len(a)+((len(a)+budget-1)//budget)*(24+3*budget)
                err=np.sqrt(np.mean(np.sum((y[:,:3].astype('f8')-a[ids,:3])**2,1)))/np.linalg.norm(np.ptp(a[:,:3],axis=0))
                state=prepare(y)
                for i,cam in enumerate(cams):
                    ps,ss=metrics(refs[i],r.render(state,cam))
                    if size==256:
                        row=check[g,m,i]
                        assert abs(float(row['psnr'])-ps)<1e-4 and abs(float(row['ssim'])-ss)<1e-6
                    rows.append([p.stem,case,g,m,i,len(buf),ps,ss,err])
        print(p.stem,case,flush=True)
    return rows

if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex,open('results/blocks.tsv','w',newline='') as f:
        out=csv.writer(f,delimiter='\t')
        out.writerow('model block group mode view bytes psnr ssim rmse'.split())
        for rows in ex.map(run,sorted(Path('models').glob('*.ply'))):
            out.writerows(rows)
            f.flush()
