"""Match the 12 original Plaza views to their reconstruction scores."""
from art import *
from transfer import read,Renderer,prepare,frame,orbit,out
import csv
def run():
    a=read(out/'horse-plaza.ply',True)
    a[:,3]=np.nan_to_num(a[:,3],neginf=-16,posinf=16)
    state=prepare(a)
    r=Renderer()
    with open('results/transfer.tsv') as f: rows=list(csv.DictReader(f,delimiter='\t'))
    canvas(152)
    X=lambda i:53+i*39
    Y=lambda v:110-v*4.85
    for i in range(12):
        im=frame(r,state,orbit('horse-plaza',i))
        field(X(i)-18.5,0,37,37,im)
        box(X(i)-18.5,0,37,37,ec=grid,lw=.45)
        label(X(i),45,str(i),8.3,muted)
    label(16,45,'View',8.6,b=True)
    label(6,104,'PSNR change (dB)',8.4,rot=90)
    for y in [-5,0,5,10]:
        line(34,Y(y),501,Y(y),muted if y==0 else grid,.7)
        label(28,Y(y),str(y).replace('-','−'),8.4,muted,a='right')
    for j,g in enumerate(['morton','kd']):
        def scores(mode):
            obs=sorted((int(d['view']),float(d['psnr'])) for d in rows if d['model']=='horse-plaza' and d['method']==g+'_'+mode)
            return np.array([p for i,p in obs])
        v=scores('pooled')-scores('local')
        print(g,'median',np.median(v),'losses',sum(v<0),'range',min(v),max(v))
        for i,t in enumerate(v):
            x=X(i)+7*(j-.5)
            line(x,Y(0),x,Y(t),colors[j],1.55)
            dot(x,Y(t),colors[j],['o','s'][j],5.3)
        dot(60+62*j,74,colors[j],['o','s'][j],5.4)
        label(66+62*j,74,['Morton','KD'][j],8.7,colors[j],True,'left')
    label(270,146,'Pooled minus local at 24 bits',8.8)
    done('angles')
if __name__=='__main__':run()
