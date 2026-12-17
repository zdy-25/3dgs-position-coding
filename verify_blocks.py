"""Re-encode every capacity setting, checking stream contents and the raw table."""
from analyze import *
from codec import read,encode,decode
with open('results/blocks.tsv') as inp:
    rows=list(csv.DictReader(inp,delimiter='\t'))
assert len(rows)==2640
for i,path in enumerate(files):
    a=read('models/'+path.stem+'.ply')
    n=len(a)
    for g in G:
        for case in ['64','128','256','512','1024','matched']:
            matched=case=='matched'
            B=64 if matched else int(case)
            for mode in (['pooled'] if matched else ['uniform','pooled']):
                obs=[r for r in rows if (r['block'],r['model'],r['group'],r['mode'])==(case,path.stem,g,mode)]
                assert sorted(int(r['view']) for r in obs)==list(range(12))
                buf,ids=encode(a,g,8,mode,B,matched)
                assert all(int(r['bytes'])==len(buf) for r in obs)
                y=decode(buf)
                assert np.all(np.isfinite(y))
                rms=np.sqrt(np.mean(np.sum((y[:,:3].astype(float)-a[ids,:3])**2,1)))/np.linalg.norm(np.ptp(a[:,:3],0))
                assert all(abs(float(r['rmse'])-rms)<1.e-9 for r in obs)
                if matched or B==256:
                    assert len(buf)==get(g,mode,24,'bytes')[i]
                    change=np.mean([float(r['psnr']) for r in obs])-get(g,mode,24)[i]
                    if matched: assert change>0
                    else: assert abs(change)<1.e-4
print('Verified 220 bitstreams, 2640 per-view rows and 20 equal-byte comparisons.')
