"""Secondary resolution diagnostic on two fixed azimuths."""
from pathlib import Path
import csv
from render import Renderer,prepare,cameras,reference,metrics
from codec import read,encode,decode

def main():
    r=Renderer()
    print(r.device)
    with open("results/resolution.tsv","w",newline="") as f:
        writer=csv.writer(f,delimiter="\t")
        writer.writerow(["model","view","width","group","mode","psnr","ssim"])
        for p in sorted(Path('models').glob('*.ply')):
            a=read(p)
            cams=list(cameras(a))
            variants={(g,m):prepare(decode(encode(a,g,8,m)[0])) for g in ['morton','kd'] for m in ['uniform','local','pooled']}
            for i in [2,7]:
                for w in [256,512,1024]:
                    ref=reference(r.render(prepare(a),cams[i],w))
                    for (g,m),scene in variants.items():
                        writer.writerow([p.stem,i,w,g,m,*metrics(ref,r.render(scene,cams[i],w))])
            print(p.stem,flush=True)
if __name__=='__main__':
    main()
