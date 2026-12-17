"""Independent re-quantization stress test. Inputs are already compressed SPZ files."""
from formats import convert,cli,out
from render import Renderer,prepare,metrics,reference
from codec import encode,decode,read
from scipy.spatial.transform import Rotation
from pathlib import Path
import subprocess,csv,hashlib,json
import numpy as np
repo='https://github.com/adityagit94/3D-Gaussian-Splat-Renderer-and-Viewer.git'
rev='da667d5d033966a554b1f62e029354ba305aad4b'
names=['horse-plaza','horse','bullet']
def orbit(name,i):
    M=Rotation.from_quat([.9734,.0491,0,.2238]).as_matrix() if name=='bullet' else np.diag([1,-1,-1])
    center,dist,el={'horse':([-.25,0,-.15],5.6,16),'bullet':([-.09,-1.85,-.16],7.5,13),'horse-plaza':([0,.6,0],6.5,9)}[name]
    theta=np.deg2rad(30*i+30)
    tilt=np.deg2rad(el)
    back=np.array([np.cos(theta)*np.cos(tilt),np.sin(tilt),np.sin(theta)*np.cos(tilt)])
    right=np.array([np.sin(theta),0,-np.cos(theta)])
    return (center+dist*back)@M,np.array([right,np.cross(right,back),-back])@M
def frame(r,scene,cam):
    keep=((scene[0][:,:3]-cam[0])@cam[1][2])>.25
    return r.render(tuple(t[keep] for t in scene),cam,limit=True)
def run():
    folder=Path('tmp/real-source')
    if not folder.exists():
        subprocess.run(['git','clone','--no-checkout',repo,folder],check=True)
        subprocess.run(['git','-C',folder,'checkout',rev],check=True)
    assert subprocess.check_output(['git','-C',folder,'rev-parse','HEAD'],text=True).strip()==rev
    out.mkdir(parents=True,exist_ok=True)
    assert json.loads((cli.parent.parent/'package.json').read_text())['version']=='3.13.1'
    r=Renderer()
    hashes={}
    with open('results/transfer.tsv','w',newline='') as f:
        w=csv.writer(f,delimiter='\t')
        w.writerow('model method view bytes n psnr ssim masked infinite_logits source_bytes'.split())
        for name in names:
            src=folder/'public/models'/(name+'.spz')
            hashes[name]=hashlib.sha256(src.read_bytes()).hexdigest()
            target=out/(name+'.ply')
            convert(src,target,['--ply-inria'])
            a=read(target,True)
            endpoints=int(np.isinf(a[:,3]).sum())
            a[:,3]=np.nan_to_num(a[:,3],posinf=16,neginf=-16)
            cams=[orbit(name,i) for i in range(12)]
            state=prepare(a)
            refs=[reference(frame(r,state,c)) for c in cams]
            for g in ('morton','kd'):
                for m in ('uniform','local','pooled'):
                    buf,ids=encode(a,g,8,m)
                    y=decode(buf)
                    if g=='morton' and m=='uniform': attr=y[ids.argsort(),3:]
                    assert np.array_equal(attr[ids],y[:,3:])
                    assert len(buf)==458+56*len(y)+792*((len(y)+255)//256)
                    state=prepare(y)
                    scores=[]
                    for i,c in enumerate(cams):
                        im=frame(r,state,c)
                        ps,ss=metrics(refs[i],im)
                        mask=refs[i][0].min(2)<.98
                        masked=-10*np.log10(np.mean((im[mask]-refs[i][0][mask])**2,dtype='f8'))
                        assert np.isfinite([ps,ss,masked]).all()
                        w.writerow([name,g+'_'+m,i,len(buf),len(y),ps,ss,masked,endpoints,src.stat().st_size])
                        scores.append(ps)
                    print(name,g,m,np.mean(scores),flush=True)
                    f.flush()
        Path('results/transfer-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
if __name__=='__main__':run()
