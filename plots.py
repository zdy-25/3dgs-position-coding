"""Plots at final print dimensions. All axes, labels, intervals and markers are vector."""
from art import *
import art,csv
from analyze import rates,G,files,names,get,diff
from evidence import blocks,interval,observations
from codec import encode,read,widths
def partitions():
    canvas(135)
    d=hd('drill')
    region=crop(d['ref'])
    for j,g in enumerate(G):
        label(45+j*93,7,['(a) Morton','(b) KD'][j],9.5,colors[j],True)
        fit(2+93*j,17,88,115,d[g][region])
    line(191,2,191,131,hair)
    label(274,7,'(c) Box sizes',9.5,b=True)
    label(431,7,'(d) Pooled widths',9.5,b=True)
    xs=np.linspace(0,.55,251)
    for i,(X,Y,ymax,steps,xtick,title) in enumerate([
        (lambda v:219+v*215,lambda v:103-v*.80,100,[0,25,50,75,100],[0,.2,.4],'Relative diagonal'),
        (lambda v:375+(v-15)*7.0,lambda v:103-v*2.38,34,[0,10,20,30],[18,21,24,27,30],'Bits per position')]):
        for v in steps:
            line(X(xs[0] if not i else 15),Y(v),X(.55 if not i else 33),Y(v),grid,.6)
            label(X(0 if not i else 15)-4,Y(v),str(v)+'%',8,muted,a='right')
        for v in xtick:label(X(v),113,str(v),8.4,muted)
        label([276,433][i],129,title,8.9)
        for j,g in enumerate(G):
            series=[]
            for f in files:
                a=read('models/'+f.stem+'.ply')
                raw,_=encode(a,g,8,'pooled')
                K=(len(a)+255)//256
                bounds=np.frombuffer(raw,'<f4',6*K,458).reshape(K,2,3)
                ls=np.linalg.norm(bounds[:,1]-bounds[:,0],axis=1)/np.linalg.norm(np.ptp(a[:,:3],0))
                w=widths(bounds,8,'pooled').sum(1)
                assert w.sum()==24*K
                if i==0:series.append((ls[:,None]<=xs).mean(0))
                else:series.append((w[:,None]==np.arange(6,49)).mean(0))
            v=100*np.mean(series,0)
            if i==0:
                path(list(zip(X(xs),Y(v))),colors[j],1.55,['-','--'][j])
                line(278,72+14*j,290,72+14*j,colors[j],1.55,['-','--'][j])
                label(294,72+14*j,['Morton','KD'][j],8.4,colors[j],True,'left')
            else:
                for t,b in enumerate(v,start=6):
                    if b>0:
                        box(X(t)-3.25+3.4*j,Y(b),3.1,Y(0)-Y(b),colors[j],z=6)
                box(462,35+13*j,6,6,colors[j],z=6)
                label(471,38+13*j,['Morton','KD'][j],8.2,colors[j],True,'left')
                print(g,'nonzero support',np.where(v>0)[0]+6,max(v))
    done('partition')

def effects():
    canvas(154)
    for x in [147,327]:line(x,1,x,150,hair)
    for i,t in enumerate(['(a) Cross-block gains','(b) Paired gains at 24 bits','(c) Geometry vs. PSNR']):
        label([72,237,417][i],6,t,9.5,b=True)
    for i,g in enumerate(G):
        for x in [19,193]:
            dot(x+60*i,21,colors[i],['o','s'][i],5.6)
            label(x+60*i+6,21,['Morton','KD'][i],8.4,colors[i],True,'left')
    for i in range(2):
        X=lambda v:[50,238][i]+v*[50,47][i]
        for v in [-.5,0,.5,1,1.5]:
            line(X(v),31,X(v),123,muted if v==0 else grid,.85 if v==0 else .5)
            label(X(v),131,str(v).replace('-','−'),8.1,muted)
        label([72,237][i],148,'Pooled minus local (dB)',8.7)
        if not i:
            for j,b in enumerate(rates):
                y=45+32*j
                label(19,y,str(b),8.7,ink,True,'right')
                for t,g in enumerate(G):
                    m,l,h,_=interval(diff(g,b,base='local'))
                    r=y-5+10*t
                    line(X(l),r,X(h),r,colors[t],1.2)
                    for v in [l,h]:line(X(v),r-2,X(v),r+2,colors[t],.85)
                    dot(X(m),r,colors[t],['o','s'][t],6)
        else:
            a,b=[diff(g,24,base='local') for g in G]
            for j,i0 in enumerate(np.argsort(-(a-b))):
                y=34+j*9.55
                label(210,y,names[i0],8.2,muted,a='right')
                line(X(b[i0]),y,X(a[i0]),y,'#99acba',1.1)
                dot(X(a[i0]),y,blue,ms=4.9)
                dot(X(b[i0]),y,orange,'s',4.7)
    X=lambda v:362+(v-4)*6.35
    Y=lambda v:90-v*36
    box(362,90,139,33,peach)
    for v in [-.5,0,.5,1,1.5]:
        label(357,Y(v),str(v).replace('-','−'),8.2,muted,a='right')
        line(362,Y(v),501,Y(v),muted if v==0 else grid,.7)
    label(335,78,'PSNR change (dB)',8.6,rot=90)
    for v in [5,10,15,20,25]:label(X(v),131,str(v),8.1,muted)
    for i,b in enumerate(rates):
        geom=100*-diff('kd',b,c='rmse')/get('kd','uniform',b,'rmse')
        gain=diff('kd',b)
        assert np.all(geom>0)
        for x,y in list(zip(X(geom),Y(gain)))+[(355+50*i,21)]:
            dot(x,y,[teal,'#624a97','#a45b06'][i],['^','o','s'][i],5.4)
        label(361+50*i,21,str(b)+' bits',8.3,a='left')
    label(430,148,'KD position RMSE reduction (%)',8.7)
    label(366,114,'PSNR loss',8.5,orange,True,'left')
    done('curves')

def sweep():
    canvas(132)
    vals=blocks()
    X=lambda v:35+v*33
    Y=lambda v:103-(v-47)*6.7
    label(83,6,'(a) Fixed precision',9.5,b=True)
    label(245,6,'(b) Position budget',9.5,b=True)
    label(424,6,'(c) Matched file size',9.5,b=True)
    for y in [49,52,55,58]:
        label(28,Y(y),str(y),8.2,muted,a='right')
        line(35,Y(y),167,Y(y))
    label(6,62,'PSNR (dB)',8.7,rot=90)
    for i,g in enumerate(G):
        z=[vals[str(64<<j),g,'pooled'].mean() for j in range(5)]
        path(list(zip([X(j) for j in range(5)],Y(np.array(z)))),colors[i],1.4,['-','--'][i])
        for j,v in enumerate(z):
            dot(X(j),Y(v),colors[i],['o','s'][i],5)
            if i==0:label(X(j),110,str(64<<j),8.1,muted)
        label([65,137][i],[85,35][i],['Morton','KD'][i],8.6,colors[i],True)
    label(94,125,'Centers per block',8.8)
    line(184,1,184,130,hair)
    line(328,1,328,130,hair)
    total=792*int(np.ceil(get(c='n')/256).sum())
    for i,B in enumerate([256,64]):
        bounds=24*int(np.ceil(get(c='n')/B).sum())
        share=100*bounds/total
        y=42+i*44
        label(197,y-11,'B = '+str(B),8.8,ink,True,'left')
        label(315,y-11,f'{share:.1f}% bounds',8.4,muted,a='right')
        box(197,y,118*share/100,14,'#ad6b18')
        box(197+118*share/100,y,118*(1-share/100),14,'#2d6874')
        label(262,y+7,f'{total-bounds:,} B',8.7,'white',True)
    label(255,115,'Offset bytes',8.6,'#2d6874',True)
    label(255,126,'after storing bounds',8.4,muted)
    X=lambda x:393+68*x
    for v in [0,.5,1,1.5]:
        line(X(v),18,X(v),101,muted if v==0 else grid)
        label(X(v),110,str(v),8.1,muted)
    dif=[vals['matched',g,'pooled']-vals['256',g,'pooled'] for g in G]
    for j,t in enumerate(np.argsort(-dif[1])):
        y=19+9*j
        label(389,y,names[t],8,muted,a='right')
        line(X(dif[0][t]),y,X(dif[1][t]),y,'#96a9b9',1.1)
        for i,z in enumerate(dif):dot(X(z[t]),y,colors[i],['o','s'][i],5)
    label(427,125,'64 minus 256 (dB)',8.7)
    done('sweep')

def render_case(key,v):
    from transfer import Renderer,prepare,frame,orbit,out,read,encode,decode
    cam=orbit(key,v)
    a=read(out/(key+'.ply'),True)
    a[:,3]=np.nan_to_num(a[:,3],neginf=-16,posinf=16)
    r=Renderer()
    images={'source':frame(r,prepare(a),cam)}
    with open('results/transfer.tsv') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    for m in ['local','pooled']:
        im=frame(r,prepare(decode(encode(a,'kd',8,m)[0])),cam)
        ps=-10*np.log10(np.mean((im-images['source'])**2,dtype='f8'))
        score,=[float(row['psnr']) for row in rows if (row['model'],row['method'],int(row['view']))==(key,'kd_'+m,v)]
        assert abs(score-ps)<1e-4
        images['kd_'+m]=im
    return images
def transfer():
    d=observations('transfer')
    canvas(149)
    for i,(key,n,v) in enumerate([('horse','Horse',11),('bullet','Bullet',0),('horse-plaza','Plaza',1)]):
        im=render_case(key,v)
        X=3+104*i
        label(X+49,6,n,9.6,b=True)
        field(X,16,99,80,im['source'][48:462])
        box(X,16,99,80,ec=grid,lw=.5)
        for j,k in enumerate(['kd_local','kd_pooled']):
            delta=abs(im[k]-im['source']).mean(2)
            field(X+50*j,98,49,37,delta[64:448],cmap='inferno',vmin=0,vmax=.016)
            label(X+50*j+24.5,143,['Local','Pooled'][j],8.5,b=True)
    line(319,2,319,134,hair)
    label(413,6,'Pooled minus local (dB)',9.5,b=True)
    X=lambda v:412+v*23
    for v in [-2,-1,0,1,2,3]:
        line(X(v),31,X(v),98,muted if v==0 else grid)
        label(X(v),106,str(v).replace('-','−'),8.3,muted)
    for i,(key,n) in enumerate([('horse','Horse'),('bullet','Bullet'),('horse-plaza','Plaza')]):
        y=40+i*24
        label(353,y,n,8.7,ink,True,'right')
        for j,g in enumerate(G):
            u=d[key,g+'_pooled'][1]-d[key,g+'_local'][1]
            y0=y-4+8*j
            line(X(0),y0,X(u),y0,colors[j],1.4)
            dot(X(u),y0,colors[j],['o','s'][j],5)
            label(X(u)+5 if u>0 else X(0)+5,y0,f'{u:+.2f}'.replace('-','−'),8.3,colors[j],True,'left')
    for j,name in enumerate(['Morton','KD']):
        dot(366+65*j,21,colors[j],['o','s'][j])
        label(373+65*j,21,name,8.6,colors[j],True,'left')
    label(328,126,'RGB error',8.5,ink,True,'left')
    cb(390,123,72,5,.016)
    done('transfer')
if __name__=='__main__':
    partitions()
    effects()
    sweep()
    transfer()


