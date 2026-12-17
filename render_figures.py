"""Additional high-resolution scientific renderings for the paper."""
from codec import read,encode,decode
from render import Renderer,prepare,cameras
from pathlib import Path
from matplotlib.colors import to_rgb
import numpy as np
palette=np.array([to_rgb(c) for c in ['#345280','#8dcaac','#ec8d47','#266ea5','#8ac8e5','#cb4b36','#f2c354','#34675a','#aa9fcf','#4faeab','#e899a4','#71568e','#452f66','#f6d9a5','#208b9e','#c5663e','#b8cd6b']])
def run():
    Path('tmp').mkdir(exist_ok=True)
    r=Renderer()
    for name in ['apple','drill','modern_arm_chair','potted_plant','measuring_tape','wet_floor_sign']:
        a=read('models/'+name+'.ply')
        cam=list(cameras(a))[2]
        out={}
        def render(x):
            return r.render(prepare(x),cam,W=1024)
        out['ref']=render(a)
        for g in ['morton','kd']:
            for m in ['uniform','local','pooled']:
                buf,ids=encode(a,g,6,m)
                out[g+m]=render(decode(buf))
            colored=a.copy()
            colored[ids,11:14]=(palette[(np.arange(len(a))//256*7)%len(palette)]-.5)/.2820947918
            colored[:,14:]=0
            out[g]=render(colored)
        if name=='modern_arm_chair':
            out['decoded']=render(decode(encode(a,'kd',8,'pooled')[0]))
        np.savez('tmp/hd_'+name+'.npz',**out)
if __name__=='__main__':run()
