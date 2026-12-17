"""Plaza distance diagnostic. No camera-dependent information enters the codec."""
from art import *
import art
from codec import read,encode,decode,widths
from formats import out
from matplotlib.colors import Normalize,LinearSegmentedColormap
def run():
    a=read(out/'horse-plaza.ply',True)
    a[:,3]=np.nan_to_num(a[:,3],neginf=-16,posinf=16)
    raw,ids=encode(a,'kd',8,'pooled')
    K=(len(a)+255)//256
    w=widths(np.frombuffer(raw,'<f4',6*K,458).reshape(K,2,3),8,'pooled').sum(1).repeat(256)[:len(a)]
    p=a[ids,:3].astype('f8')-[0,-.6,0]
    r=np.linalg.norm(p,axis=1)
    canvas(174)
    cmap=LinearSegmentedColormap.from_list('bits',['#3e348c','#2473b3','#63c8b6','#efcd6a','#bb481d'])
    for i,(n,x,lim) in enumerate([('(a) Plaza',1,120),('(b) Around the statue',146,10)]):
        label(x+66,6,n,9.5,b=True)
        box(x,16,132,132,'#f1f5f6',grid,lw=.45)
        X=x+66+p[:,0]/lim*66
        Y=82-p[:,2]/lim*66
        sel=(np.maximum(abs(p[:,0]),abs(p[:,2]))<lim)
        assert sel.any()
        art.ax.scatter(X[sel],Y[sel],s=.26 if not i else .33,c=w[sel],cmap=cmap,norm=Normalize(12,36),rasterized=True,lw=0,zorder=3)
        if i==0:
            box(x+60.5,76.5,11,11,ec=ink,lw=.8,z=5)
            for j in [0,1]:
                line(x+71.5,76.5+11*j,146,16+132*j,'white',1.65)
                line(x+71.5,76.5+11*j,146,16+132*j,muted,.65,'--')
        else:
            for c,lw in [('white',2.2),(ink,.95)]:
                art.ax.add_patch(Circle((x+66,82),42.9,fc='none',ec=c,lw=lw,zorder=5))
        for c,v in [('white',2.5),(ink,1.2)]:
            line(x+6,139,x+32.4,139,c,v)
        label(x+19.2,132,['48','4'][i],8.4,ink,True,bbox=dict(fc='white',ec='none',pad=.3))
    field(9,154,120,6,np.linspace(12,36,256)[None,:],cmap=cmap,vmin=12,vmax=36)
    for i in range(5):label(9+i*30,168,str(12+6*i),8.1)
    label(210,161,'Bits per center under KD pooling',8.6,muted)
    line(289,2,289,171,hair)
    label(400,6,'(c) Position RMSE by distance',9.5,b=True)
    Y=lambda v:134-4.05*v
    X=lambda i:323+24.3*i
    for t in [0,5,10,15,20,25]:
        line(322,Y(t),501,Y(t))
        label(318,Y(t),str(t),8.2,a='right')
    label(298,86,'RMSE (× 1,000)',8.5,rot=90)
    bins=6.5*2.**np.arange(-2,5)
    idx=np.searchsorted(bins,r,side='left')
    print('Plaza radial bins',np.bincount(idx))
    for j,m in enumerate(['local','pooled']):
        buf,order=encode(a,'kd',8,m)
        assert np.array_equal(ids,order)
        dist=np.linalg.norm(decode(buf)[:,:3]-a[ids,:3],axis=1)
        vals=[float(np.sqrt(np.mean(dist[idx==i]**2))*1000) for i in range(8)]
        print(m,vals)
        col=[ink,orange][j]
        ys=Y(np.array(vals))
        path(list(zip(X(np.arange(8)),ys)),col,1.45,['--','-'][j])
        for i,y in enumerate(ys):dot(X(i),y,col,['o','s'][j],5.4)
        x=334+86*j
        line(x,22,x+15,22,col,1.5,['--','-'][j])
        label(x+21,22,m.title(),8.8,col,True,'left')
    for i,t in enumerate(['1.63','3.25','6.5','13','26','52','104','∞']):
        label(X(i),145,t,8,muted)
    label(412,162,'Upper radial bin edge (scene units)',8.8)
    done('plaza')
if __name__=='__main__':run()
