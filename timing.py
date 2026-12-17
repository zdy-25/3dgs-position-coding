"""Single-process warm codec timings. Times exclude IO and rendering."""
from time import perf_counter_ns
from analyze import files,G,M,product,save
from codec import read,encode,decode
import numpy as np
import csv
def measure():
    rng=np.random.default_rng(42)
    with open('results/timing.tsv','w',newline='') as f:
        w=csv.writer(f,delimiter='\t')
        w.writerow('model group mode trial encode_ms decode_ms'.split())
        for p in files:
            x=read('models/'+p.stem+'.ply')
            cases=list(product(G,M))
            for i in range(-1,7):
                rng.shuffle(cases)
                for g,m in cases:
                    t=perf_counter_ns()
                    b,ids=encode(x,g,8,m)
                    u=perf_counter_ns()
                    y=decode(b)
                    v=perf_counter_ns()
                    if i>=0:w.writerow([p.stem,g,m,i,(u-t)/1e6,(v-u)/1e6])
def table():
    with open('results/timing.tsv') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==420
    t=[]
    for g,m in product(G,M):
        times=[]
        for a in ['encode_ms','decode_ms']:
            models=[]
            for p in files:
                v=[r for r in rows if (r['model'],r['group'],r['mode'])==(p.stem,g,m)]
                assert sorted(int(r['trial']) for r in v)==list(range(7))
                models.append(np.median([float(r[a]) for r in v]))
            times.append(f'{np.mean(models):.2f}')
        t.append(['Morton' if g=='morton' else 'KD',m.title()]+times)
    save('timing',t)
if __name__=='__main__':
    measure()
    table()
