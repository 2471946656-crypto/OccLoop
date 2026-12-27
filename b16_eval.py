"""Frozen source-only selection, then whole-group evaluation."""
from b16 import *
from b15 import unit,soft
import csv


def classic(x,sharp,clip,channel):
    chroma = np.ptp(x,axis=-1)
    s = soft(np.minimum(chroma-55,0)*sharp)
    raw = [x.mean(-1),x.max(-1),x.min(-1),np.median(x,axis=-1)][channel]
    a = (raw*s).sum(-1)
    if clip:
        med = np.median(a,axis=-1,keepdims=True)
        a = np.clip(a,med-clip,med+clip)
    d,_ = unit(a)
    return scores(d[:,0],d[:,1])[0].argmax(1)


def tune():
    x,c,v,y,e = data(161000)
    grid = [(s,b,k) for s in [0,.025,.07,.2,1] for b in [0,14,30] for k in range(4)]
    best = min(grid,key=lambda cfg:int((classic(x,*cfg)!=y).sum()))
    (ROOT/'config.json').write_text(json.dumps(best)+'\n')
    print(best)


def weights(key):
    with np.load(ROOT/f'{key}.npz') as f:
        return list(f.values())


def evaluate(start):
    x,c,v,y,e = data(start)
    good = v&(e.max((1,2))<=5)
    cfg = json.loads((ROOT/'config.json').read_text())
    pred = {'classic':classic(x,*cfg)}
    z = invariant(x)
    w = weights('select')
    pred['network'],write,d = predict(z,w)
    pred['uniform'] = predict(z,weights('uniform'),(0,0))[0]
    pred['no_write'] = predict(z,w,(0,1))[0]
    pred['no_read'] = predict(z,w,(1,0))[0]
    # Hold positions at B15 calibration to quantify dependence on localization.
    with np.load(ROOT/f'{start}.npz') as f:
        grid = np.load(OLD/'grid.npy')
        frames = f['frames']
        fixed = np.stack([frames[:,4*t+j,grid[t,j,...,1],grid[t,j,...,0]]
                          for t in range(2) for j in range(2)],1)
        fixed = fixed.reshape(len(y),2,2,3,36,3).transpose(0,1,3,4,2,5).astype('f')
    pred['fixed_pixels'] = predict(invariant(fixed),w)[0]
    np.savez_compressed(ROOT/f'memory{start}.npz',centers=c,valid=v,error=e,write=write,memory=d)
    with (ROOT/f'{start}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','truth','located','max_px',*pred])
        writer.writerows(zip(range(start,start+len(y)),y,good.astype(int),e.max((1,2)),*pred.values()))
    stats = dict(n=len(y),localized=int(good.sum()),median_px=float(np.median(e)),
                 p95_px=float(np.percentile(e,95)))
    idx = np.random.default_rng(16).integers(len(y),size=(10000,len(y)))
    for name,a in pred.items():
        # Fixed pixel control only reports permutation errors. No detected centers.
        if name=='fixed_pixels':
            stats[name] = dict(raw=int((a!=y).sum()))
            continue
        fail = (a!=y)|~good
        delta = fail.astype(int)-((pred['network']!=y)|~good)
        stats[name] = dict(errors=int(fail.sum()),matched_errors=int(((a!=y)&good).sum()),
            raw=int((a!=y).sum()),ci=np.percentile(delta[idx].mean(1),[.625,99.375]).round(5).tolist())
    (ROOT/f'{start}.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(start,stats)


if __name__=='__main__':
    tune()
    for start in [162000,163000]:
        evaluate(start)
