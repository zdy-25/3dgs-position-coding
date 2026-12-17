"""Verify paired tests, create tables and inspect allocation by distance in Plaza."""
from analyze import *
from codec import read,widths,encode,decode,planes_for
from formats import out
def interval(x):
    idx=np.random.default_rng(42).integers(0,10,(20000,10))
    lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5])
    return x.mean(),lo,hi,int(sum(x>0))
def contrasts():
    table=[]
    for b in rates:
        m,k=(diff(g,b,base='local') for g in G)
        for i,t in enumerate([m,k,m-k,get('kd',b=b)-get(m='pooled',b=b)]):
            mean,l,h,n=interval(t)
            print(b,i,*(round(v,4) for v in [mean,l,h,n,min(t),max(t)]))
            table.append([str(b),['Morton','KD','Interaction','KD U $-$ Morton P'][i],f'{mean:+.3f}',f'{l:+.3f}',f'{h:+.3f}',str(n)])
    save('contrasts',table)
    table=[]
    side=[]
    for g,m in product(G,M):
        row=[('Morton' if g=='morton' else r'\midrule KD') if m=='uniform' else '',m.title()]
        side.append([g.title() if g=='morton' else 'KD',m.title()]+[f'{get(g,m,b,c).mean()/scale:.3f}' for c,scale in [('zstd',1e6),('block_sd',1)] for b in rates])
        for c,scale,dec in [('psnr',1,2),('foreground',1,2),('ssim',1e6,0),('rmse',1e6,1)]:
            for b in rates:
                def score(v,w):
                    x=get(v,w,b,c).mean()
                    return round((1-x if c=='ssim' else x)*scale,dec)
                val=score(g,m)
                best=(max if c in ('psnr','foreground') else min)(score(u,v) for u,v in product(G,M))
                s=f'{val:.{dec}f}'
                row.append(r'\textbf{'+s+'}' if val==best else s)
        table.append(row)
    save('matrix',table)
    save('secondary',side)
    for b in rates:
        for code,c in [('mask','foreground'),('dss','ssim'),('xyz','rmse')]:
            def cell(i,g,m):
                v=get(g,m,b,c)[i]
                return f'{v:.2f}' if c=='foreground' else f'{(1-v if c=="ssim" else v)*1e6:.1f}'
            save(code+str(b),[[n]+[cell(i,g,m) for g,m in product(G,M)] for i,n in enumerate(names)])
def observations(key):
    with open('results/'+key+'.tsv') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    fields=['bytes','psnr','ssim','masked','n','infinite_logits']+(['source_bytes'] if key=='transfer' else [])
    d={}
    for r in rows:
        k=r['model'],r['method']
        d.setdefault(k,[]).append([int(r['view'])]+[float(r[x]) for x in fields])
    assert len(d)=={'formats':80,'transfer':18}[key]
    for k,l in d.items():
        x=np.array(l)
        assert np.array_equal(np.sort(x[:,0]),np.arange(12)) and np.isfinite(x).all()
        assert np.ptp(x[:,1])==0 and (np.ptp(x[:,5:],0)==0).all()
        d[k]=x[:,1:].mean(0)
    return d
def formats():
    table=[]
    per=[]
    d=observations('formats')
    keys=['compressed.ply','spz']+[g+'_'+m for g,m in product(G,['fixed','local','pooled'])]
    for i,key in enumerate(keys):
        x=np.array([d[f.stem,key] for f in files])
        assert np.array_equal(x[:,4],get(c='n'))
        if i>=2:assert np.array_equal(x[:,0],458+get(c='n')*56+np.ceil(get(c='n')/256)*1048)
        size=int(x[:,0].sum())
        avg=x.mean(0)
        tag=['Compressed PLY','SPZ v4',r'\midrule Morton F','Morton L','Morton P','KD F','KD L','KD P'][i]
        table.append([tag,f'{size/1e6:.3f}',f'{avg[1]:.2f}',f'{avg[2]:.5f}',f'{avg[3]:.2f}'])
        print(key,size,avg[1:4])
    save('formats',table)
    for i,f in enumerate(files):
        per.append([names[i]]+[f'{d[f.stem,k][1]:.2f}' for k in keys])
    save('formatdetail',per)
def transfer():
    d=observations('transfer')
    keys=[g+'_'+m for g,m in product(G,M)]
    files=['horse','bullet','horse-plaza']
    tables=[[],[],[]]
    for n,file in zip(['Horse','Bullet','Plaza'],files):
        x=np.array([d[file,k] for k in keys])
        assert np.ptp(x[:,0])==0
        print(n,x[0],x[:,1])
        tables[0].append([n]+[f'{v:.2f}' for v in x[:,1]])
        tables[1].append([n]+[f'{int(x[0,i]):,}' for i in [4,5,6,0]])
        tables[2].append([n]+[f'{v:.5f}' for v in x[:,2]])
    for f,t in zip(['transfer','transferbytes','transferssim'],tables):save(f,t)
def plaza():
    a=read(out/'horse-plaza.ply',True)
    a[:,3]=np.nan_to_num(a[:,3],neginf=-16,posinf=16)
    table=[]
    for g,m in product(G,M):
        buf,ids=encode(a,g,8,m)
        y=decode(buf)
        e=np.linalg.norm(y[:,:3]-a[ids,:3],axis=1)
        r=np.linalg.norm(a[ids,:3]-[0,-.6,0],axis=1)
        w=widths(np.frombuffer(buf,'<f4',6*((len(a)+255)//256),458).reshape(-1,2,3),8,m).sum(1).repeat(256)[:len(a)]
        stats=[v for c in [r<=6.5,r>6.5] for v in [w[c].mean(),np.sqrt(np.mean(e[c]**2))*1000,np.median(e[c])*1000]]
        assert (r<=6.5).sum()==25226
        table.append(['Morton' if g=='morton' else 'KD',m.title()]+[f'{v:.2f}' for v in stats])
    save('plaza',table)
def blocks():
    with open('results/blocks.tsv') as f: rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==len({tuple(row[k] for k in ['model','block','group','mode','view']) for row in rows})==2640
    values={}
    grid=[]
    for s in ['64','128','256','512','1024','matched']:
        total=0
        for file in files:
            model=[row for row in rows if row['block']==s and row['model']==file.stem]
            assert len({x['bytes'] for x in model})==1
            total+=int(model[0]['bytes'])
            if s=='matched':assert int(model[0]['bytes'])==int(get(c='bytes')[files.index(file)])
        row=[s if s!='matched' else r'\midrule 64$^\ast$',f'{total:,}']
        for g,m in product(G,['uniform','pooled']):
            if s=='matched' and m=='uniform':
                row.append('---')
                continue
            scores=[]
            for f in files:
                obs=[r for r in rows if (r['model'],r['block'],r['group'],r['mode'])==(f.stem,s,g,m)]
                assert sorted(int(r['view']) for r in obs)==list(range(12))
                scores.append(np.mean([float(r['psnr']) for r in obs]))
            values[s,g,m]=np.array(scores)
            row.append(f'{np.mean(scores):.2f}')
        grid.append(row)
    save('capacity',grid)
    n=get(c='n')
    box_cost=24*int((np.ceil(n/64)-np.ceil(n/256)).sum())
    padding_saved=3*int((np.ceil(n/256)*256-np.ceil(n/64)*64).sum())
    assert box_cost==113160 and padding_saved==2496
    assert int(grid[0][1].replace(',',''))-int(grid[2][1].replace(',',''))==box_cost-padding_saved==110664
    gaps=[values['matched',g,'pooled']-values['256',g,'pooled'] for g in G]
    for gap in gaps:
        print('matched',interval(gap),gap.round(3))
    save('blockdetail',[[name]+[f'{values[s,g,"pooled"][i]:.2f}' for g,s in product(G,['256','64','matched'])]+[f'{gap[i]:+.2f}' for gap in gaps] for i,name in enumerate(names)])
    return values
if __name__=='__main__':
    contrasts()
    formats()
    transfer()
    plaza()
    blocks()
