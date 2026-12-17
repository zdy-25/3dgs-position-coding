"""Aggregate paired measurements, check the design, generate LaTeX tables."""
import numpy as np
from pathlib import Path
import csv
from itertools import product

names=['Apple','Register','Drill','Extinguisher','Bulb','Tape','Chair','Cleaner','Plant','Sign']
files=sorted(Path('results').glob('*.csv'))
assert len(files)==10
G=['morton','kd']
M=['uniform','local','pooled']
rates=[18,24,30]
keys=list(product(G,M,rates))+[('control','attr',0)]
fields='n ply bytes zstd rmse block_sd psnr ssim foreground'.split()
data={k:[] for k in keys}
for path in files:
    with path.open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==228 and all(r['model']==path.stem for r in rows)
    for k in keys:
        subset=[r for r in rows if (r['group'],r['mode'],int(r['bits']))==k]
        assert sorted(int(r['view']) for r in subset)==list(range(12))
        v=np.array([[float(r[c]) for c in fields] for r in subset])
        assert np.isfinite(v).all() and (np.ptp(v[:,:6],0)==0).all()
        data[k].append(v.mean(0))
    for b in rates:
        assert len({r['bytes'] for r in rows if int(r['bits'])==b})==1
def get(g='morton',m='uniform',b=24,c='psnr'):
    return np.array(data[g,m,b])[:,fields.index(c)]
def diff(g='morton',b=24,c='psnr',base='uniform'):
    return get(g,'pooled',b,c)-get(g,base,b,c)
def save(name,rows):
    Path('paper/'+name+'.tex').write_text('\n'.join(' & '.join(row)+r' \\' for row in rows)+'\n')
if __name__=='__main__':
    table=[]
    for b,g,m in product(rates,G,M):
        avg=lambda c:get(g,m,b,c).mean()
        vals=[avg('psnr'),avg('ssim'),avg('foreground'),avg('rmse')*1e6,avg('zstd')/1e6,avg('block_sd')]
        print(b,g,m,np.round(vals,6))
        table.append([str(b),g.title() if g=='morton' else 'KD',m.title(),*[format(x,fmt) for x,fmt in zip(vals,['.2f','.5f','.2f','.1f','.3f','.2f'])]])
    for start in (0,6,12):
        for i in (3,4,5,6):
            # Styling follows the displayed precision, including ties.
            numbers=[float(row[i]) for row in table[start:start+6]]
            best=(min if i==6 else max)(numbers)
            for j,x in enumerate(numbers):
                if x==best: table[start+j][i]=r'\textbf{'+table[start+j][i]+'}'
        if start: table[start][0]=r'\midrule '+table[start][0]
    save('summary',table)
    attr=get('control','attr',0)
    print('attribute',attr.mean(),get('control','attr',0,'ssim').mean(),get('control','attr',0,'foreground').mean())
    print('bytes',get(c='n').sum(),get(c='ply').sum(),[get(b=b,c='bytes').sum() for b in rates])
    size=[[name,*[str(int(v)) for v in [get(c='n')[i],get(c='ply')[i],*[get(b=b,c='bytes')[i] for b in rates]]],f'{attr[i]:.2f}'] for i,name in enumerate(names)]
    save('sizes',size)
    for b in rates:
        bymodel=[[name,*[f'{get(g,m,b)[i]:.2f}' for g,m in product(G,M)],f'{diff(b=b)[i]:+.2f}',f'{diff("kd",b)[i]:+.2f}'] for i,name in enumerate(names)]
        save('rate'+str(b),bymodel)
        def cell(i,g,m):
            mask=get(g,m,b,'foreground')[i]
            loss=(1-get(g,m,b,'ssim')[i])*1e6
            rmse=get(g,m,b,'rmse')[i]*1e6
            return f'{mask:.2f} / {loss:.0f} / {rmse:.0f}'
        save('extra'+str(b),[[name,*[cell(i,g,m) for g,m in product(G,M)]] for i,name in enumerate(names)])
        for g in G:
            d=diff(g,b)
            print(b,g,'gains',np.round(d,3),'avg',d.mean(),'median',np.median(d),'wins',sum(d>0),'vs local',diff(g,b,base='local').mean())
    print('interaction',(diff(base='local')-diff('kd',base='local')).mean())
    print('foreground',diff(c='foreground').mean(),'SSIM',diff(c='ssim').mean(),'KD uniform vs Morton pooled',get('kd')-get(m='pooled'))
    print('rmse',diff('kd',c='rmse')*1e6)
    print('bootstrap',np.percentile(np.random.default_rng(42).choice(diff(),(20000,10)).mean(1),[2.5,97.5]))
