"""Compare actual file formats and an independent, equal-length 32-bit control."""
import csv,subprocess,hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from codec import read,encode,decode
from render import Renderer,prepare,cameras,metrics,reference

cli=Path('baselines/node_modules/@playcanvas/splat-transform/bin/cli.mjs')
if not cli.exists(): cli=Path('tmp/pc/node_modules/@playcanvas/splat-transform/bin/cli.mjs')
out=Path('tmp/interop')
def convert(x,y,args=()):
    run=subprocess.run(['node',str(cli),'-w',*args,str(x),str(y)],capture_output=True,text=True,encoding='utf-8',errors='replace')
    if run.returncode: raise RuntimeError(run.stdout+run.stderr)
def run(file):
    assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads(Path('results/sources.json').read_text())[file.name]
    a=read(file)
    r=Renderer()
    cams=list(cameras(a))
    scene=prepare(a)
    refs=[reference(r.render(scene,cam)) for cam in cams]
    rows=[]
    def assess(method,y,size):
        assert len(a)==len(y)
        state=prepare(y)
        for i,cam in enumerate(cams):
            im=r.render(state,cam)
            ps,ss=metrics(refs[i],im)
            assert np.isfinite([ps,ss]).all()
            mask=refs[i][0].min(2)<.98
            masked=-10*np.log10(np.mean((im[mask]-refs[i][0][mask])**2,dtype='f8'))
            rows.append([file.stem,method,i,size,len(a),ps,ss,masked,int(np.isinf(y[:,3]).sum())])
        print(file.stem,method,size,round(np.mean([x[5] for x in rows[-12:]]),3),flush=True)
    for ext,opts in [('compressed.ply',[]),('spz',['--spz-version','4'])]:
        target=out/(file.stem+'.'+ext)
        restored=out/(file.stem+'_'+ext.split('.')[0]+'_decoded.ply')
        convert(file,target,opts)
        convert(target,restored,['--ply-inria'])
        # At decoded alpha 0 or 1 the logit is infinite. expit preserves these exact endpoints.
        y=read(restored,allow_infinite_logits=True)
        assess(ext,y,target.stat().st_size)
    attr=None
    for group in ['morton','kd']:
        for mode in ['uniform','local','pooled']:
            buf,ids=encode(a,group,32,mode)
            assert len(buf)==458+56*len(a)+1048*((len(a)+255)//256)
            y=decode(buf)
            if attr is None: attr=y[ids.argsort(),3:]
            assert np.array_equal(attr[ids],y[:,3:])
            assess(group+'_'+('fixed' if mode=='uniform' else mode),y,len(buf))
    return rows
if __name__=='__main__':
    out.mkdir(parents=True,exist_ok=True)
    assert json.loads((cli.parent.parent/'package.json').read_text())['version']=='3.13.1'
    with ProcessPoolExecutor(3) as ex,open('results/formats.tsv','w',newline='') as f:
        w=csv.writer(f,delimiter='\t')
        w.writerow('model method view bytes n psnr ssim masked infinite_logits'.split())
        for rows in ex.map(run,sorted(Path('models').glob('*.ply'))):
            w.writerows(rows)
            f.flush()
