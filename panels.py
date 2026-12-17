"""Manuscript illustrations drawn from splats, actual bit streams and measured errors."""
from art import *
import art
from analyze import get,rates,names
from codec import encode,decode,read,widths
from itertools import product

def teaser():
    canvas(143)
    d=hd('apple')
    ref=d['ref']
    # Same patch and identical absolute-error limits in both rows.
    xx,yy,s=482,268,331
    cropbox=np.s_[yy:yy+s,xx:xx+s]
    label(59,6,'Source',9.5,b=True)
    region=crop(ref,7)
    X,Y,r=fit(0,15,117,114,ref[region])
    x=X+(xx-region[1].start)*r
    y=Y+(yy-region[0].start)*r
    t=s*r
    for c,w in [('white',2.4),(ink,1.1)]:box(x,y,t,t,ec=c,lw=w,z=6)
    for i in [0,1]:
        line(x+t,y+i*t,129,15+110*i,'white',1.8)
        line(x+t,y+i*t,129,15+110*i,ink,.65)
    label(154,6,'Blocks',9.5,b=True)
    label(213,6,'RGB error',9.5,b=True)
    for j,(g,m) in enumerate([('morton','pooled'),('kd','uniform')]):
        Y=15+57*j
        field(129,Y,53,53,d[g][cropbox])
        field(186,Y,53,53,abs(d[g+m]-ref).mean(2)[cropbox],cmap='inferno',vmin=0,vmax=.05)
        line(245,Y+6,245,Y+47,colors[j],1.5)
        label(251,Y+19,['Morton','KD'][j],9.7,colors[j],True,'left')
        label(251,Y+33,m.title(),9,ink,False,'left')
    cb(181,133,48,4,.05)
    line(299,1,299,140,hair)
    label(403,6,'KD uniform minus Morton pooled',9.5,b=True)
    X=lambda v:342+v*37
    for v in range(4):
        line(X(v),21,X(v),112,muted if not v else grid,.8 if not v else .55)
        label(X(v),121,str(v),8.5)
    for j,b in enumerate(rates):
        delta=get('kd',b=b)-get(m='pooled',b=b)
        assert min(delta)>0
        y=35+j*32
        label(334,y,str(b)+' bits',8.5,muted,False,'right')
        line(X(min(delta)),y,X(max(delta)),y,grid,1)
        pts=[]
        for u in sorted(delta):
            for z in [0,-1,1,-2,2,-3,3]:
                t=y+4.45*z
                if all((t-q)**2+(X(u)-v)**2>21 for v,q in pts):break
            pts.append((X(u),t))
            dot(X(u),t,blue,ms=4.7)
        a=X(delta.mean())
        line(a,y-10,a,y+10,orange,1.35)
        label(500,y,f'+{delta.mean():.2f}',9,orange,True,'right')
    label(418,136,'PSNR difference (dB)',9)
    done('teaser')

def cloud(p,x,y,size,c):
    """Oblique projection of true box vertices and all 256 centers, with a uniform scale."""
    v=np.array(list(product([0,1],repeat=3)))
    corners=p.min(0)+v*np.ptp(p,0)
    P=np.array([[.85,.40],[-.70,.55],[0,-1.]])
    u=corners@P
    r=size/np.ptp(u,0).max()
    center=(u.min(0)+u.max(0))/2
    def project(q):return (q@P-center)*r+[x,y]
    for i,a in enumerate(v):
        for j,b in enumerate(v[:i]):
            if (a!=b).sum()==1:
                path(project(corners[[i,j]]),muted,.48,'--' if i==1 or j==1 else '-')
    art.ax.scatter(*project(p).T,s=1.25,color=c,alpha=.65,edgecolors='none',zorder=5)

def stack(buf,k,i,x,y):
    table=np.frombuffer(buf,'u1',32*24*k,458+24*k).reshape(-1,32)
    a=np.unpackbits(table[i:i+4],axis=1).reshape(4,16,16)
    for l in range(4):
        cen=np.array([x,y-6*l])
        proj=np.array([[2.34,1.04],[-2.34,1.04]])
        def poly(p,c,z,ec='none',lw=.3):
            art.ax.add_patch(Polygon(cen+np.array(p)@proj,fc=c,ec=ec,lw=lw,zorder=z))
        z=10+2*l
        poly([[0,0],[16,0],[16,16],[0,16]],'#e5f0f5',z,ink,.55)
        for h,j in zip(*np.where(a[l])):
            poly([[h,j],[h+1,j],[h+1,j+1],[h,j+1]],'#265377',z+1)
def pipeline():
    canvas(213)
    d=hd('modern_arm_chair')
    reg=crop(d['ref'],8)
    a=read('models/modern_arm_chair.ply')
    raw,ids=encode(a,'kd',8,'pooled')
    k=(len(a)+255)//256
    w=widths(np.frombuffer(raw,'<f4',k*6,458).reshape(k,2,3),8,'pooled')
    for x,title in [(56,'1   Group centers'),(175,'2   Bound each block'),(303,'3   Allocate bits'),(448,'4   Pack planes')]:
        label(x,6,title,9.6,b=True)
    for x in [118,232,375]:
        line(x,16,x,44,hair)
        line(x,76,x,101,hair)
        arrow(x-7,60,x+7,60)
    fit(0,23,52,68,d['ref'][reg])
    fit(57,23,52,68,d['kd'][reg])
    label(54,103,'49,817 splats',8.7)
    for j,i in enumerate([3,25]):
        y=34+44*j
        cloud(a[ids[256*i:256*(i+1)],:3],153,y,36,teal if not j else blue)
        label(181,y-5,'Block '+str(i),8.9,ink,True,'left')
        label(181,y+6,'256 pts',8.4,muted,False,'left')
        t=249
        for n,col in zip(w[i],[blue,teal,'#a56024']):
            for b in range(n):box(t+b*3.55,y+1,3.08,7,col)
            label(t+3.55*n/2,y-6,str(n),8.5,col,True)
            t+=3.55*n+2
        label(365,y+3,str(w[i].sum()),9.6,ink,True,'right')
    label(175,103,'195 boxes',8.7)
    for col,x,s in zip([blue,teal,'#a56024'],[271,299,327],['x','y','z']):
        box(x-5,99.5,7,7,col)
        label(x+5,103,s,9,c=ink,a='left')
    stack(raw,k,int(w[:25].sum()),444,45)
    label(445,88,'256 bits per plane',8.6)
    label(445,102,'4,680 planes',8.7)
    path([(444,110),(444,113),(325,113)],muted,.85)
    arrow(325,113,325,119,muted)
    for x,X,tag,count,fc in [(0,116,'Header + ranges',458,'#e9edf0'),(118,231,'Block bounds',24*k,'#dbefea'),(233,375,'Position planes',32*24*k,'#dbe9f7'),(377,504,'Attributes',56*len(a),'#f4e8d9')]:
        box(x,120,X-x,31,fc)
        label((x+X)/2,129,tag,9,ink,True)
        label((x+X)/2,142,f'{count:,} bytes',8.7)
    assert len(raw)==2944650
    # Decoder consumes the stored fields from top to bottom.
    path([(58,151),(58,160),(175,160),(175,151)],muted,.85)
    arrow(105,160,105,172)
    label(105,182,'Recompute widths',9.4,ink,True)
    label(105,196,'Same gain ranking',8.6,muted)
    arrow(152,185,189,185)
    arrow(270,151,270,172)
    label(251,182,'Recover centers',9.4,ink,True)
    label(251,196,'Unpack and rescale',8.6,muted)
    arrow(313,185,341,185)
    path([(395,151),(395,160)],muted,.85)
    arrow(395,160,395,172)
    label(388,182,'Join attributes',9.4,ink,True)
    label(388,196,'Block order',8.6,muted)
    arrow(427,185,448,185)
    fit(453,156,49,56,d['decoded'][reg])
    done('pipeline')

def crops():
    canvas(218)
    for x,t in [(44,'Full view'),(125,'Source'),(204,'Local'),(283,'Pooled'),(377,'Local'),(456,'Pooled')]:
        label(x,20,t,9.1,b=True)
    for x,X,t in [(3,323,'Rendered RGB'),(339,496,'Mean absolute RGB error')]:
        y=6
        label((x+X)/2,y,t,9.4,muted,True)
        size=[40,61][x==339]
        for q,s in [(x,(x+X)/2-size),((x+X)/2+size,X)]:line(q,y,s,y,muted,.65)
    for i,(n,x,y) in enumerate([('wet_floor_sign',234,223),('measuring_tape',319,307),('potted_plant',181,127)]):
        d=hd(n)
        ref=d['ref']
        region=crop(ref)
        Y=29+i*58
        X,Z,r=fit(0,Y,73,55,ref[region])
        xx=X+(2*x-region[1].start)*r
        yy=Z+(2*y-region[0].start)*r
        s,t=184,134
        for c,l in [('white',2),('#bf2e19',1.1)]:
            box(xx,yy,s*r,t*r,ec=c,lw=l,z=6)
        for k in [0,1]:
            line(xx+s*r,yy+k*t*r,87,Y+k*55,'white',1.5)
            line(xx+s*r,yy+k*t*r,87,Y+k*55,'#bd432a',.55)
        loc=np.s_[2*y:2*y+t,2*x:2*x+s]
        for j,key in enumerate(['ref','mortonlocal','mortonpooled']):
            a=d[key]
            field(87+j*79,Y,76,55,a[loc])
            box(87+j*79,Y,76,55,ec=grid,lw=.45)
            if j:field(339+(j-1)*79,Y,76,55,np.abs(a-ref).mean(2)[loc],cmap='inferno',vmin=0,vmax=.06)
    cb(357,208,108,4,.06)
    label(203,210,'Morton order   /   18 position bits',8.7,muted)
    done('crops')
if __name__=='__main__':
    teaser()
    pipeline()
    crops()

