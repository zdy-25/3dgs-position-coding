"""Separate proxy, measured position error, and image gains of cross-block allocation."""
from evidence import *
def gains():
    rows=[]
    for b in rates:
        d={}
        for g in G:
            z=[]
            for f in files:
                a=read('models/'+f.stem+'.ply')
                k=(len(a)+255)//256
                buf,_=encode(a,g,b//3,'pooled')
                box=np.frombuffer(buf,'<f4',6*k,458).reshape(-1,2,3)
                r=box[:,1].astype(float)-box[:,0]
                def Q(mode):return np.sum((r/((1<<widths(box,b//3,mode))-1))**2)
                z.append(10*np.log10(Q('local')/Q('pooled')))
            d[g]=[np.mean(z),np.mean(20*np.log10(get(g,'local',b,'rmse')/get(g,'pooled',b,'rmse'))),diff(g,b,base='local').mean()]
        rows.append([str(b)]+[f'{v:.3f}' for g in G for v in d[g]]+[f'{v:.3f}' for v in np.subtract(*d.values())])
    save('mechanism',rows)
    table=[]
    for key,opts in [('resolution',[256,512,1024]),('order',[0,1])]:
        with open('results/'+key+'.tsv') as fp:rows=list(csv.DictReader(fp,delimiter='\t'))
        for s in opts:
            y=[]
            for g,m in product(G,M):
                if key=='order' and not s:
                    y.append(get(g,m).mean())
                    continue
                v=[float(r['psnr']) for r in rows if r['group']==g and r['mode']==m and (key=='order' or int(r['width'])==s)]
                assert len(v)==(120 if key=='order' else 20)
                y.append(np.mean(v))
            label=([r'\midrule Decoded','Source'][s] if key=='order' else '$'+str(s)+'^2$')
            table.append([label]+[f'{v:.2f}' for v in y]+[f'{y[2]-y[1]-y[5]+y[4]:.3f}'])
    save('diagnostic',table)
    for key in ['formats','transfer']:
        d=observations(key)
        samples=[f.stem for f in files] if key=='formats' else ['horse','bullet','horse-plaza']
        def interaction(s):
            return (d[s,'morton_pooled'][1]-d[s,'morton_local'][1])-(d[s,'kd_pooled'][1]-d[s,'kd_local'][1])
        D=np.array([interaction(s) for s in samples])
        if key=='formats':
            assert names[int(D.argmax())]=='Sign'
            assert [n for n,v in zip(names,D) if v<0]==['Register','Chair','Cleaner','Plant']
        print(key,D.round(4),interval(D) if key=='formats' else '')
if __name__=='__main__':gains()
