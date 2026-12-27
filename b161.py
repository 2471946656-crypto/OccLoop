"""Frozen B16.1 challenge: independent oblique support and stronger matching rules."""
from b16_eval import *


def glare(frames,start):
    g = np.random.default_rng(start+300000)
    for seq in frames:
        for t in [0,1]:
            u = g.integers(184,220) if t==0 else g.integers(36,72)
            v = g.integers(28,164)
            seq[4*t+1,v-14:v+14,u-14:u+14] = [45,184,167]


def challenge(check):
    start = 164000
    with np.load(ROOT/f'{start}.npz') as f:
        frames = f['frames']
        glare(frames,start)
        x,c,v = sample(frames,f['cal'],f['corners'],check)
        e = np.linalg.norm(c-f['centers'],axis=3)
        y = (f['truth'][:,None]==P).all(2).argmax(1)
    good = v&(e.max((1,2))<=5)
    pred = predict(invariant(x),weights('select'))[0]
    rule = classic(x,1,0,0)
    name = 'checked' if check else 'unchecked'
    np.savez_compressed(ROOT/f'{name}.npz',centers=c,error=e,valid=v,pred=pred,rule=rule,truth=y)
    return dict(localized=int(good.sum()),errors=int(((pred!=y)|~good).sum()),
                conditional=int(((pred!=y)&good).sum()),masked_errors=int(((rule!=y)|~good).sum()))


def audit(start):
    x,c,v,y,e = data(start)
    good = v&(e.max((1,2))<=5)
    net = predict(invariant(x),weights('select'))[0]
    grid = [(s,b,k) for s in [0,.025,.07,.2,1] for b in [0,14,30] for k in range(4)]
    # Cache reductions; no target-tuned parameter feeds back into any policy.
    table = []
    fixed = classic(x,1,0,0)
    for k in range(4):
        raw = [x.mean(-1),x.max(-1),x.min(-1),np.median(x,axis=-1)][k]
        for s in [0,.025,.07,.2,1]:
            a = (raw*soft(np.minimum(np.ptp(x,axis=-1)-55,0)*s)).sum(-1)
            for b in [0,14,30]:
                med = np.median(a,axis=-1,keepdims=True)
                d,_ = unit(np.clip(a,med-b,med+b) if b else a)
                pred = scores(d[:,0],d[:,1])[0].argmax(1)
                table.append([int(((pred!=y)|~good).sum()),s,b,k])
    diff = ((fixed!=y)|~good).astype(int)-((net!=y)|~good)
    draw = np.random.default_rng(16).choice(diff,(10000,len(diff)))
    return dict(net=int(((net!=y)|~good).sum()),masked=int(((fixed!=y)|~good).sum()),
        ci=np.percentile(draw.mean(1),[.625,99.375]).tolist(),hindsight=min(table))


if __name__=='__main__':
    evaluate(164000)
    stats = {}
    for s in [162000,163000,164000]:
        stats[s] = audit(s)
        print(s,stats[s],flush=True)
    for check in [False,True]:
        stats[str(check)] = challenge(check)
        print(check,stats[str(check)],flush=True)
    (ROOT/'audit.json').write_text(json.dumps(stats,indent=2)+'\n')
