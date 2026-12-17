"""Compress and restore standard degree-three 3DGS PLY files."""
from pathlib import Path
import argparse
import numpy as np
from plyfile import PlyData,PlyElement
from codec import encode,decode,read,MODES

def restore(stream,path):
    a=decode(stream)
    keys=['x','y','z','nx','ny','nz']+[f'f_dc_{i}' for i in range(3)]
    keys+=[f'f_rest_{i}' for i in range(45)]+['opacity']
    keys+=[f'scale_{i}' for i in range(3)]+[f'rot_{i}' for i in range(4)]
    v=np.zeros(len(a),dtype=[(key,'<f4') for key in keys])
    values=v.view('<f4').reshape(-1,len(keys))
    values[:,:3]=a[:,:3]
    values[:,6:54]=a[:,11:]
    values[:,54:]=a[:,3:11]
    PlyData([PlyElement.describe(v,'vertex')],byte_order='<').write(str(path))
    assert np.array_equal(read(path),a)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['encode','decode'])
    parser.add_argument('source',type=Path)
    parser.add_argument('target',type=Path)
    parser.add_argument('--partition',choices=['kd','morton'],default='kd')
    parser.add_argument('--mode',choices=MODES,default='pooled')
    parser.add_argument('--bits',choices=[18,24,30],default=24,type=int)
    parser.add_argument('--capacity',choices=[64,128,256,512,1024],default=256,type=int)
    parser.add_argument('--match-256',action='store_true',help='Match 256-center bytes using 64 centers, 24 bits, pooled')
    args=parser.parse_args()
    if args.target.exists():
        parser.error('Choose a new output file')
    if args.operation=='encode':
        if args.match_256 and (args.capacity,args.bits,args.mode)!=(64,24,'pooled'):
            parser.error('--match-256 requires --capacity 64 --bits 24 --mode pooled')
        args.target.write_bytes(encode(read(args.source),args.partition,args.bits//3,args.mode,args.capacity,args.match_256)[0])
    else:
        restore(args.source.read_bytes(),args.target)
    print(args.target,args.target.stat().st_size,'bytes')
