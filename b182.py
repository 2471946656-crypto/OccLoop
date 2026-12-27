"""Post-failure wider training and controlled substitution of the memory matcher."""
import json
import csv
import numpy as np
from b18_eval import SEEDS,load,labels,ROOT,infer,rule,score


def geometric(x,ang,area,size,brightness):
    g,s = rule(x,ang,size)
    t = x[:,:,0]
    g[t[...,5]>area] = -1e4
    lum = t[...,2:5].mean(-1)
    return g,s-brightness*np.abs(lum[:,0,:,None]-lum[:,1,None,:])


def tune():
    x,y,ang = [np.concatenate(pair) for pair in zip(load(182000),load(189000))]
    target = labels(x,y).numpy()>=0
    valid = x[:,:,0,:,5]>0
    def local(g,d):
        return int((((g>=d)&valid)==target).all((1,2)).sum())
    def pick(g,s,d,cs):
        return max((int(score(x,y,g,s,d,c)[:,1].sum()),d,c) for c in cs)
    cfg = {}
    for seed in SEEDS:
        g,s = infer(x,seed,'wide')
        d = max(range(-5,6),key=lambda v:local(g,v))
        cfg[str(seed)] = pick(g,s,d,range(-3,4))
    for key,a in [('known',ang),('constant',36.)]:
        g,_ = rule(x,a,0)
        _,area,d = max((local(np.where(x[:,:,0,:,5]>area,-1e4,g),d),area,d)
                       for area in [75,95,120,200,10000] for d in [-1,-1.5,-2,-2.5,-3,-4,-5])
        best = []
        for size in [0,15,30,50]:
            for b in [0,.25,.5]:
                g,s = geometric(x,a,area,size,b)
                best.append((*pick(g,s,d,[-12,-18,-24,-30,-40,-50,-65]),area,size,b))
        cfg[key] = max(best)
    (ROOT/'wide.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(cfg,flush=True)


def evaluate(start):
    cfg = json.loads((ROOT/'wide.json').read_text())
    base = json.loads((ROOT/'config.json').read_text())
    x,y,a = load(start)
    z = x.copy()
    z[:,:,1] = np.roll(x[:,:,1],1,axis=0)
    stats = {}
    with (ROOT/f'wide{start}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['seed','method','entry','exit','links','localized','correct','false_new'])
        def add(name,g,s,d,c):
            stats[name] = score(x,y,g,s,d,c,w,start,name)
        for name,ang in [('constant',36.),('known',a)]:
            _,gd,gc,*args = cfg[name]
            gate,sim = geometric(x,ang,*args)
            add(name,gate,sim,gd,gc)
        for i in SEEDS:
            k = str(i)
            _,d,c = cfg[k]
            g,s = infer(x,i,'wide')
            add('wide'+k,g,s,d,c)
            add('shuffle'+k,infer(z,i,'wide')[0],s,d,c)
            add('hybrid'+k,gate,s,gd,c)
            add('rgb'+k,g,sim,d,gc)
            add('delta'+k,*infer(x,i,'delta'),*base['delta'+k][1:])
    counts = {k:dict(zip(['localized','correct','false_new'],map(int,v.sum(0)))) for k,v in stats.items()}
    def avg(k):
        if k in stats:
            return stats[k][:,1]
        return np.mean([stats[k+str(i)][:,1] for i in SEEDS],0)
    paired = {}
    for m,k in [('wide','known'),('wide','constant'),('wide','shuffle'),('wide','delta'),
                ('wide','rgb'),('hybrid','known'),('hybrid','wide')]:
        diff = avg(m)-avg(k)
        draws = np.random.default_rng(18).choice(diff,(10000,len(diff))).mean(1)
        paired[m+'-'+k] = [float(diff.mean()),*np.percentile(draws,[1.25,98.75]).tolist()]
    (ROOT/f'wide{start}.json').write_text(json.dumps(dict(counts=counts,paired=paired),indent=2)+'\n')
    print(start,{k:float(avg(k).mean()) for k in ['constant','known','wide','delta','shuffle','rgb','hybrid']},flush=True)


if __name__=='__main__':
    tune()
    for s in (183000,184000,185000,186000):
        evaluate(s)
