"""Perspective anisotropic Gaussian projection with tiled OpenCL compositing."""
import numpy as np
import pyopencl as cl
from scipy.spatial.transform import Rotation
from scipy.special import expit
from scipy.ndimage import gaussian_filter

KERNEL="""
__kernel void draw(__global const float *s,__global const int *ids,
                   __global const int *starts,__global float *out,int W){
 int i=get_global_id(0), j=get_global_id(1),tile=(j/8)*(W/8)+i/8;
 float3 color=(float3)(0.0f);
 float trans=1.f;
 for(int k=starts[tile]; k<starts[tile+1]; ++k){
    __global const float *p=s+9*ids[k];
    float dx=i+0.5f-p[0], dy=j+0.5f-p[1];
    float r2=dx*dx*p[2]+2.f*dx*dy*p[3]+dy*dy*p[4];
    if(r2>16.f) continue;
    float a=fmin(.99f,p[5]*exp(-.5f*r2));
    color+=trans*a*vload3(0,p+6);
    trans*=1.f-a;
    if(trans<.0001f) break;
 }
 vstore3(clamp(color+trans,0.f,1.f),j*W+i,out);
}
"""
def basis(v):
    x,y,z=v.T
    c=.4886025119
    return np.column_stack([-c*y,c*z,-c*x,1.09254843*x*y,-1.09254843*y*z,
        .315391565*(3*z*z-1),-1.09254843*x*z,.546274215*(x*x-y*y),
        -.59004359*y*(3*x*x-y*y),2.89061144*x*y*z,-.4570458*y*(5*z*z-1),
        .37317633*z*(5*z*z-3),-.4570458*x*(5*z*z-1),1.44530572*z*(x*x-y*y),
        -.59004359*x*(x*x-3*y*y)])

def cameras(a):
    x=a[:,:3].astype('f8')
    center=(x.min(0)+x.max(0))/2
    radius=np.linalg.norm(x-center,axis=1).max()
    for i in range(12):
        az=i*np.pi/6
        el=np.deg2rad(20 if i%2==0 else -20)
        back=np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)])
        right=np.array([-np.sin(az),np.cos(az),0])
        yield center+3*radius*back, np.array([right,np.cross(right,back),-back])

def prepare(a):
    a=a.astype('f8')
    L=Rotation.from_quat(a[:,[8,9,10,7]]).as_matrix()*np.exp(a[:,None,4:7])
    return a,L,expit(a[:,3])

def project(scene,cam,W,source_xyz=None,limit=False):
    a,L,opacity=scene
    eye,R=cam
    d=a[:,:3]-eye
    sh=basis(d/np.linalg.norm(d,axis=1,keepdims=True))
    rgb=np.maximum(0,.5+.2820947918*a[:,11:14]+np.einsum('nci,ni->nc',a[:,14:].reshape(-1,3,15),sh))
    pts=d@R.T
    z=pts[:,2]
    assert np.all(z>0)
    f=1.2*W
    uv=pts[:,:2]/z[:,None]
    xy=uv*f+W/2
    if limit:
        uv=uv.clip(-1.3*W/(2*f),1.3*W/(2*f))
    t=R@L
    J=(t[:,:2]-uv[:,:,None]*t[:,2:])*((f/z)[:,None,None])
    V=J@J.transpose(0,2,1)+np.eye(2)*.3
    inv=np.linalg.inv(V)
    rad=4*np.sqrt(V.diagonal(axis1=1,axis2=2))
    order=(z if source_xyz is None else ((source_xyz-eye)@R.T)[:,2]).argsort(kind='stable')
    s=np.column_stack([xy,inv[:,0],inv[:,1,1],opacity,rgb])[order].astype('f4')
    a0=np.floor((xy-rad)/8).astype(int).clip(0,W//8)[order]
    a1=(np.floor((xy+rad)/8).astype(int)+1).clip(0,W//8)[order]
    nx,ny=(a1-a0).T
    count=nx*ny
    ids=np.repeat(np.arange(len(s),dtype='i4'),count)
    idx=np.arange(len(ids))-(np.cumsum(count)-count)[ids]
    tile=(a0[ids,1]+idx//nx[ids])*(W//8)+a0[ids,0]+idx%nx[ids]
    starts=np.r_[0,np.cumsum(np.bincount(tile,minlength=(W//8)**2))].astype('i4')
    return s,ids[tile.argsort(kind='stable')],starts

class Renderer:
    def __init__(self):
        dev=max([d for p in cl.get_platforms() for d in p.get_devices()],
                key=lambda d:(d.name=='gfx1201',d.max_compute_units))
        self.ctx=cl.Context([dev])
        self.queue=cl.CommandQueue(self.ctx)
        self.kernel=cl.Program(self.ctx,KERNEL).build().draw
        self.device=(dev.name,dev.driver_version,dev.global_mem_size)
    def render(self,scene,cam,W=512,check=False,source_xyz=None,limit=False):
        assert W%8==0
        arr=project(scene,cam,W,source_xyz,limit)
        mf=cl.mem_flags
        bufs=[cl.Buffer(self.ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=v) for v in arr]
        out=np.empty((W,W,3),'f4')
        result=cl.Buffer(self.ctx,mf.WRITE_ONLY,out.nbytes)
        self.kernel(self.queue,(W,W),(8,8),*bufs,result,np.int32(W))
        cl.enqueue_copy(self.queue,out,result).wait()
        if check:
            # Exhaustive depth traversal independent of tile lists, on sampled pixels.
            x,y,A,B,C,o,*rgb=arr[0].astype('f8').T
            errors=[]
            for i,j in np.random.default_rng(42).integers(0,W,(128,2)):
                u=i+.5-x
                v=j+.5-y
                r=A*u*u+2*B*u*v+C*v*v
                keep=r<=16
                al=np.minimum(.99,o[keep]*np.exp(-.5*r[keep]))
                trans=np.r_[1,np.cumprod(1-al)]
                n=min(len(al),np.searchsorted(-trans,-1e-4,side='right'))
                c=((trans[:n]*al[:n])@np.array(rgb)[:,keep].T[:n]+trans[n]).clip(0,1)
                errors.append(np.max(abs(c-out[j,i])))
            print('GPU sampled max error',max(errors))
            assert max(errors)<.0001
        return out

def blur(a):
    return gaussian_filter(a,(1.5,1.5,0),truncate=3.333333333)[5:-5,5:-5]
def reference(x):
    m=blur(x)
    return x,m,blur(x*x)-m*m
def metrics(ref,y):
    x,m,var=ref
    n=blur(y)
    ssim=(2*m*n+.01**2)/(m*m+n*n+.01**2)*(2*(blur(x*y)-m*n)+.03**2)/(var+blur(y*y)-n*n+.03**2)
    return -10*np.log10(np.mean((x-y)**2,dtype='f8')),ssim.mean(dtype='f8')
