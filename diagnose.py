"""Post hoc intervention: use source depth order, keeping decoded footprints."""
import csv
from pathlib import Path
from render import Renderer,prepare,cameras,reference,metrics
from codec import read,encode,decode,B
import numpy as np
from concurrent.futures import ProcessPoolExecutor

def run(file):
    a=read(file)
    n=len(a)
    r=Renderer()
    cams=list(cameras(a))
    scene=prepare(a)
    refs=[reference(r.render(scene,cam)) for cam in cams]
    rows=[]
    for g in ['morton','kd']:
        for mode in ['uniform','local','pooled']:
            buf,ids=encode(a,g,8,mode)
            y=decode(buf)
            errors=np.sum((a[ids,:3].astype(float)-y[:,:3])**2,1)
            sums=np.add.reduceat(errors,np.arange(0,n,B))
            k=len(sums)
            share=np.sort(sums)[-int(np.ceil(.1*k)):].sum()/sums.sum()
            bounds=np.frombuffer(buf,'<f4',k*6,458).reshape(k,2,3)
            lengths=np.linalg.norm(bounds[:,1]-bounds[:,0],axis=1)/np.linalg.norm(np.ptp(a[:,:3],0))
            state=prepare(y[ids.argsort()])
            for i,cam in enumerate(cams):
                psnr,ssim=metrics(refs[i],r.render(state,cam,source_xyz=a[:,:3]))
                rows.append([file.stem,g,mode,i,psnr,ssim,share,np.median(lengths),np.percentile(lengths,95)])
    print(file,flush=True)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex,open('results/order.tsv','w',newline='') as f:
        writer=csv.writer(f,delimiter='\t')
        writer.writerow('model group mode view psnr ssim top10 median p95'.split())
        for rows in ex.map(run,sorted(Path('models').glob('*.ply'))): writer.writerows(rows)
