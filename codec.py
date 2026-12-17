"""Fixed-rate degree-3 Gaussian codec. Each bit plane has B/8 bytes."""
import struct
import numpy as np
from plyfile import PlyData
B=256
TAGS={256:b'GB01',64:b'GB02',128:b'GB03',512:b'GB04',1024:b'GB05'}
MODES=['uniform','local','pooled']
def planes_for(n,B,b,matched):
    if matched:
        # Special tag GB06. The reference budget is fully specified by N and b.
        assert B==64 and b==8
        return (((n+255)//256)*792-24*((n+63)//64))//8
    return ((n+B-1)//B)*3*b
HEADER=struct.Struct('<4sIBB')
def read(path,allow_infinite_logits=False):
    v=PlyData.read(str(path))['vertex']
    fields=['x','y','z','opacity']+[f'{k}_{i}' for k,n in [('scale',3),('rot',4),('f_dc',3),('f_rest',45)] for i in range(n)]
    a=np.column_stack([v[k] for k in fields]).astype('<f4')
    if allow_infinite_logits:
        assert np.isfinite(a[:,:3]).all() and np.isfinite(a[:,4:]).all() and not np.isnan(a[:,3]).any()
    else:
        assert np.isfinite(a).all()
    return a

def hilbert(points,bits=10):
    """Vectorized 3-D Hilbert indices for integer XYZ using Skilling's transpose."""
    t=points.astype('u4',copy=True)
    for i in range(bits-1,0,-1):
        flag=1<<i
        lower=flag-1
        for j in range(3):
            invert=(t[:,j]&flag)!=0
            exchange=np.where(invert,0,(t[:,j]^t[:,0])&lower).astype('u4')
            t[:,0]^=np.where(invert,lower,exchange).astype('u4')
            t[:,j]^=exchange
    t[:,1]^=t[:,0]
    t[:,2]^=t[:,1]
    flip=np.zeros(len(t),'u4')
    for i in range(1,bits):
        flip^=((t[:,2]>>i)&1)*((1<<i)-1)
    t^=flip[:,None]
    return sum(((t[:,j]>>i)&1)<<(3*i+2-j) for i in range(bits) for j in range(3))

def ordering(x,group,B=B):
    if group in ('morton','hilbert'):
        p=np.rint((x-x.min(0))/np.maximum(np.ptp(x,0),1.e-20)*1023).astype('u4')
        if group=='hilbert':
            return hilbert(p).argsort(kind='stable')
        code=sum(((p[:,j]>>i)&1)<<(3*i+j) for i in range(10) for j in range(3))
        return code.argsort(kind='stable')
    assert group=='kd'
    def split(ids):
        if len(ids)<=B: return ids
        u=x[ids]
        idx=ids[u[:,np.ptp(u,axis=0).argmax()].argsort(kind='stable')]
        cut=((len(ids)+B-1)//B//2)*B
        return np.concatenate((split(idx[:cut]),split(idx[cut:])))
    return split(np.arange(len(x)))

def widths(bounds,b,mode,planes=None):
    assert 2<=b<=16 or b==32
    n=len(bounds)
    if b==32:   # GB07 study tag uses the total, not the per-axis base.
        if mode=='uniform': return np.tile([11,10,11],(n,1))
        planes=32*n
    if mode=='uniform': return np.full((n,3),b,dtype=int)
    r=bounds[:,1].astype('f8')-bounds[:,0]
    cost=1./np.square(2.**np.arange(2,17)-1)
    gain=r[:,:,None]**2*(cost[:-1]-cost[1:])
    rows=n if mode=='local' else 1
    rank=(-gain.reshape(rows,-1)).argsort(kind='stable',axis=1)
    mask=np.zeros_like(rank)
    if planes is None: planes=3*n*b
    assert 6*n<=planes<=48*n and planes%rows==0
    np.put_along_axis(mask,rank[:,:(planes-6*n)//rows],1,axis=1)
    return mask.reshape(n,3,-1).sum(2)+2

def encode(a,group,b,mode,B=B,matched=False):
    n=len(a)
    special=b==32
    if special: assert B==256 and not matched
    if matched: assert mode=='pooled' and B==64 and b==8
    total=32*((n+B-1)//B) if special else planes_for(n,B,b,matched)
    ids=ordering(a[:,:3],group,B)
    y=a[ids]
    x=np.pad(y[:,:3],((0,(-n)%B),(0,0)),mode='edge').reshape(-1,B,3)
    bounds=np.stack([x.min(1),x.max(1)],1).astype('<f4')
    w=widths(bounds,b,mode,total)
    levels=(1<<w)-1
    lo,hi=bounds[:,0].astype('f8'),bounds[:,1].astype('f8')
    u=np.rint((x-lo[:,None])/np.maximum(hi-lo,1e-30)[:,None]*levels[:,None]).astype('u2')
    row,j,bit=np.nonzero(np.arange(16)<w[:,:,None])
    planes=np.packbits((u[row,:,j]>>bit[:,None])&1,axis=1)
    attr=y[:,3:]
    limits=np.stack([attr.min(0),attr.max(0)]).astype('<f4')
    q=np.rint((attr-limits[0])/np.maximum(limits[1]-limits[0],1e-30)*255).astype('u1')
    tag=b'GB07' if special else (b'GB06' if matched else TAGS[B])
    buf=HEADER.pack(tag,n,b,MODES.index(mode))+limits.tobytes()+bounds.tobytes()+planes.tobytes()+q.tobytes()
    assert len(buf)==458+len(bounds)*24+total*(B//8)+56*n
    return buf,ids

def decode(buf):
    magic,n,b,m=HEADER.unpack_from(buf)
    matched=magic==b'GB06'
    if magic==b'GB07':
        assert b==32
        B=256
        total=32*((n+B-1)//B)
    else:
        B=64 if matched else {v:k for k,v in TAGS.items()}[magic]
        total=planes_for(n,B,b,matched)
    k=(n+B-1)//B
    if len(buf)!=458+k*24+total*(B//8)+56*n: raise ValueError('Invalid stream')
    limits=np.frombuffer(buf,'<f4',112,10).reshape(2,56)
    bounds=np.frombuffer(buf,'<f4',k*6,458).reshape(k,2,3)
    w=widths(bounds,b,MODES[m],total)
    raw=np.frombuffer(buf,'u1',total*(B//8),458+24*k).reshape(-1,B//8)
    bits=np.unpackbits(raw,axis=1).astype('u2')
    u=np.zeros((k,B,3),dtype='u2')
    offsets=np.cumsum(w.ravel()).reshape(k,3)-w
    for i in range(w.max()):
        row,j=np.nonzero(w>i)
        u[row,:,j]|=bits[offsets[row,j]+i]<<i
    lo,hi=bounds[:,0].astype('f8'),bounds[:,1].astype('f8')
    x=(lo[:,None]+u/((1<<w)-1)[:,None]*(hi-lo)[:,None]).reshape(-1,3)[:n]
    q=np.frombuffer(buf,'u1',n*56,len(buf)-n*56).reshape(n,56)
    attr=limits[0]+q.astype('f4')/255*(limits[1]-limits[0])
    return np.column_stack([x,attr]).astype('f4')
