"""Paired background intervention. Identical proposal cleanup for both methods."""
import json
import csv
import numpy as np
from b183 import ROOT,SEEDS,load,gate,infer,geometric,score,evidence


def cleanup(start,x):
    out = x.copy()
    with np.load(ROOT/f'{start}.npz') as f:
        frames = f['frames'][:,[1,0,5,4]]
    for obs,im in zip(out.reshape(-1,7,6),frames.reshape(-1,72,96,3)):
        y,u = np.where(np.ptp(im,2)>33)
        rgb = im[y,u]
        for row in obs:
            if row[5]>0:
                same = (rgb==row[2:5]).all(1)
                if max(np.ptp(y[same]),np.ptp(u[same]))>=15:
                    row[:] = 0
    return out


def run():
    cfg = json.loads((ROOT/'wide.json').read_text())
    thresholds = json.loads((ROOT/'pose.json').read_text())
    _,d,c,*args = cfg['known']
    table = {}
    with np.load(ROOT/'192000.npz') as a,np.load(ROOT/'192000_neutral.npz') as b:
        for key in ('points','meta','angles','xml'):
            np.testing.assert_array_equal(a[key],b[key])
        assert (a['frames']!=b['frames']).any((1,2,3,4)).all()
    with (ROOT/'paired.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['seed','method','entry','exit','links','localized','correct','false_new'])
        for domain,start in [('neutral','192000_neutral'),('color',192000)]:
            raw,y,a = load(start)
            for tag,x in [('raw',raw),('short',cleanup(start,raw))]:
                p = domain+'_'+tag+'_'
                def add(k,u,v,r,t):
                    table[p+k] = score(x,y,u,v,r,t,w,192000,p+k)
                g,s = geometric(x,a,*args)
                add('known',g,s,d,c)
                obs = evidence(x,a)
                for i in SEEDS:
                    k = str(i)
                    _,wc = infer(x,i,'wide')
                    cut = cfg[k][2]
                    add('pose'+k,gate(obs,i),wc,thresholds[k],cut)
                    add('hybrid'+k,g,wc,d,cut)
    counts = {k:dict(zip(['localized','correct','false_new'],map(int,v.sum(0)))) for k,v in table.items()}
    def avg(k):
        if k in table:
            return table[k][:,1]
        return np.mean([table[k+str(i)][:,1] for i in SEEDS],0)
    effects = {}
    def compare(a,b):
        diff = avg(a)-avg(b)
        draws = np.random.default_rng(18).choice(diff,(10000,len(diff))).mean(1)
        effects[a+' minus '+b] = [float(diff.mean()),*np.percentile(draws,[1.25,98.75]).tolist()]
    for t in ('raw','short'):
        for method in ('known','pose','hybrid'):
            compare('color_'+t+'_'+method,'neutral_'+t+'_'+method)
        for domain in ('color','neutral'):
            p = domain+'_'+t+'_'
            compare(p+'pose',p+'known')
            compare(p+'pose',p+'hybrid')
            print(p,[round(float(avg(p+k).mean()),4) for k in ('known','pose','hybrid')])
    (ROOT/'paired.json').write_text(json.dumps(dict(counts=counts,paired=effects),indent=2)+'\n')


if __name__=='__main__':
    run()
