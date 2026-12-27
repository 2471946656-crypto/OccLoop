"""Score one chosen action per scene. Repeated outcomes are for evaluation only."""
import csv
import json
import numpy as np
import torch
from b23_model import data,estimate,restore,SEEDS,DEV
from b24_train import restore as ranknet
from b24_bank import TEST,ROOT,N,R
from b22_eval import quota,anchors,interval,B


def load(s,r):
    with np.load(ROOT/f'cache{s}_{r}.npz') as f:
        return {k:torch.from_numpy(f[k]) for k in f.files}


def choices(d):
    yield 'rule',d['rule_action'],None,None
    yield 'previous',d['action'][:,0],None,None
    for seed in SEEDS:
        for k,model in [('value',restore(seed)),('rank',ranknet(seed))]:
            p,_,g = estimate(model,d,0)
            a = g.argmax(1)
            after = p[:,:,1]+p[:,:,3]
            yield k+str(seed),a,g.numpy(),after.numpy()
            if k=='rank':
                yield 'guard'+str(seed),a,g.numpy(),after.numpy()


def decide(d,k,a):
    if k=='rule':
        return d['rule'].argmax(1).numpy(),d['rank'].numpy(),np.zeros(len(a),bool)
    z = d['out'][torch.arange(len(a)),0,a]
    pre = d['pre'][:,0]
    keep = (pre.argmax(1)!=z.argmax(1)) & (pre.amax(1)>z.amax(1)+.05) & k.startswith('guard')
    z = torch.where(keep[:,None],pre,z)
    return z.argmax(1).numpy(),z.amax(1).numpy(),keep.numpy()


def diagnose(ok,g,p,a):
    i = np.arange(N)
    count = ok.sum(0)
    pair = count[:,:,None]>count[:,None,:]
    delta = g[:,:,None]-g[:,None,:]
    wins = ((delta>0)+.5*(delta==0))*pair
    mixed = pair.any((1,2))
    pair_score = (wins.sum((1,2))/pair.sum((1,2)).clip(1))[mixed]
    n = count[i,a]
    prob = p[i,a]
    disagree = 2*n*(R-n)/(R*(R-1))
    predicted = 2*prob*(1-prob)
    order = np.argsort(predicted)
    return dict(pair_win=pair_score.mean(),mixed=mixed.sum().item(),
                unstable=((n>0)&(n<R)).mean(),always_right=(n==R).mean(),
                lucky=((n==1)&ok[0,i,a]).mean(),predicted=float(predicted.mean()),
                disagreement=disagree.mean(),low=disagree[order[:N//2]].mean(),
                high=disagree[order[N//2:]].mean())


def run(s,cuts):
    ds = [load(s,r) for r in range(R)]
    d = ds[0]
    for v in ds[1:]:
        for key in ('prefix','ctx','y','twins','rule_action'):
            torch.testing.assert_close(v[key],d[key])
        torch.testing.assert_close(v['pre'][:,0],d['pre'][:,0])
        torch.testing.assert_close(v['action'][:,0],d['action'][:,0])
    y = d['y'].numpy()
    pre = d['pre'][:,0].argmax(1).numpy()
    ok = np.stack([v['out'][:,0].argmax(2).numpy()==y[:,None] for v in ds])
    stats,diag,blocks = {},{},{}
    with (ROOT/f'{s}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('scene repeat method action truth twin pre raw guess keep confidence release forced n0 n1 n2 n3'.split())
        for k,a,g,p in choices(d):
            if g is not None:
                diag[k] = diagnose(ok,g,p,a.numpy())
                np.savez_compressed(ROOT/f'{s}_{k}.npz',gain=g,prob=p)
            rows = []
            for r,v in enumerate(ds):
                guess,c,keep = decide(v,k,a)
                accept,forced = quota(c,cuts[k])
                raw = decide(v,'rank',a)[0] if k.startswith('guard') else guess
                err = guess!=y
                rows.append(np.stack([err,2*(accept&err),(pre==y)&err,(pre!=y)&~err,
                                      keep&(raw!=y)&~err,keep&(raw==y)&err],1))
                for i,counts in enumerate(ok.sum(0)):
                    w.writerow([s+i,r,k,int(a[i]),y[i],int(v['twins'][i]),pre[i],raw[i],guess[i],
                                int(keep[i]),float(c[i]),int(accept[i]),int(forced[i]),*counts])
            blocks[k] = np.mean(rows,0).reshape(-1,B,6).mean(1)
    for k in ('value','rank','guard','previous','rule'):
        ids = [k] if k in blocks else [k+str(j) for j in SEEDS]
        blocks[k] = np.mean([blocks[m] for m in ids],0)
        stats[k] = dict(zip('wrong released_wrong damage repair protected lost'.split(),blocks[k].mean(0).tolist()))
        if ids[0] in diag:
            stats[k].update({field:float(np.mean([diag[m][field] for m in ids])) for field in diag[ids[0]]})
    diff = {k:[interval(x) for x in (blocks[k]-blocks['rank']).T[:2]] for k in stats if k!='rank'}
    report = dict(stats=stats,minus_rank=diff,heads=diag)
    (ROOT/f'{s}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(s,[(k,round(v['wrong'],4)) for k,v in stats.items()],flush=True)


if __name__=='__main__':
    dev = data(DEV)
    cuts = {k:anchors(decide(dev,k,a)[1]) for k,a,_,_ in choices(dev)}
    (ROOT/'anchors.json').write_text(json.dumps(cuts,indent=2)+'\n')
    for split in TEST:
        run(split,cuts)
