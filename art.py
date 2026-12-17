"""Point-coordinate vector layout primitives for single- and two-column figures."""
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon,Rectangle,FancyArrowPatch,Circle
from matplotlib import font_manager
font='Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'Liberation Sans'
plt.rcParams.update({'font.family':[font,'DejaVu Sans'],'pdf.fonttype':42,'mathtext.fontset':'stix','axes.unicode_minus':True,'image.composite_image':False})
ink='#192735'; muted='#465668'; grid='#ccd5da'; hair='#dce3e7'
blue='#2466a7'; orange='#c34d23'; teal='#008375'; gold='#e2991b'
pale='#ecf3fa'; peach='#fceee5'
colors=[blue,orange]
def canvas(h,w=504):
    global ax,fig
    fig=plt.figure(figsize=(w/72,h/72))
    ax=fig.add_axes([0,0,1,1],xlim=(0,w),ylim=(h,0))
    ax.axis('off')
def label(x,y,s,size=8.7,c=ink,b=False,a='center',rot=0,**kwargs):
    ax.text(x,y,s,fontsize=size,color=c,ha=a,va='center',weight='bold' if b else 'normal',rotation=rot,zorder=8,**kwargs)
def line(x,y,X,Y,c=grid,lw=.65,ls='-',**kwargs):
    ax.plot([x,X],[y,Y],color=c,lw=lw,ls=ls,solid_capstyle='round',zorder=4,**kwargs)
def path(points,c=grid,lw=.65,ls='-'):
    ax.plot(*np.array(points).T,color=c,lw=lw,ls=ls,zorder=4)
def arrow(x,y,X,Y,c=ink,lw=.95,sz=7):
    ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',shrinkA=0,shrinkB=0,color=c,lw=lw,mutation_scale=sz,zorder=6))
def box(x,y,w,h,fc='none',ec='none',lw=.7,z=2):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=lw,zorder=z))
def dot(x,y,c=blue,m='o',ms=5,ec='white',ew=.5,z=7):
    ax.plot(x,y,marker=m,linestyle='none',c=c,ms=ms,mec=ec,mew=ew,zorder=z)
def field(x,y,w,h,d,**kw):
    ax.imshow(d,extent=(x,x+w,y+h,y),aspect='auto',interpolation='none',zorder=1,**kw)
def hd(name):return np.load('tmp/hd_'+name+'.npz')
def crop(d,p=8):
    i,j=np.where(d.min(2)<.97)
    return np.s_[max(0,i.min()-p):i.max()+p+1,max(0,j.min()-p):j.max()+p+1]
def fit(x,y,w,h,d):
    H,W=d.shape[:2]
    r=min(w/W,h/H)
    dx,dy=x+(w-W*r)/2,y+(h-H*r)/2
    field(dx,dy,W*r,H*r,d)
    return dx,dy,r
def cb(x,y,w,h,v,legend=True):
    field(x,y,w,h,np.linspace(0,1,256)[None,:],cmap='inferno',vmin=0,vmax=1)
    if legend:
        label(x-4,y+h/2,'0',8,a='right')
        label(x+w+4,y+h/2,str(v),8,a='left')
def done(name):
    fig.savefig('paper/figures/'+name+'.pdf',dpi=450)
    Path('tmp').mkdir(exist_ok=True)
    fig.savefig('tmp/'+name+'.png',dpi=180)
    plt.close(fig)
