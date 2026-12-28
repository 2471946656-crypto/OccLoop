"""Online light reassignment, exact switch and release budgets."""
import csv
import json
import numpy as np
import torch
from b23_eval import auc
from b23_model import DEV,data
from b26_model import restore as previous
from b27_model import SEEDS,initial,inputs,restore,prefix,load,labels
from b27_bank import TEST,N,R,ROOT

B = 30
BUDGETS = (1,3,6)
METHODS = ('uncertain','failure','b26','gate','route','both')
FIELDS = ('opportunity','attempt','rescue','harm','wrong','persistent','disagreement',
          'released_wrong','same_wrong','forced_change','forced_release')


def quota(scores,anchors,limit):
    # Dynamic empirical quantile with linear interpolation. Only earlier scores are visible.
    x = np.asarray(scores).reshape(-1,B)
    out = np.zeros_like(x,bool)
    forced = out.copy()
    left = np.full(len(x),limit)
    i = np.arange(len(x))
    for t in range(B):
        hist = np.sort(np.column_stack([np.broadcast_to(anchors,(len(x),len(anchors))),x[:,:t]]),1)
        pos = (1-left/(B-t))*(hist.shape[1]-1)
        lo,hi = np.floor(pos).astype(int),np.ceil(pos).astype(int)
        cut = hist[i,lo]+(pos-lo)*(hist[i,hi]-hist[i,lo])
        forced[:,t] = left==B-t
        out[:,t] = forced[:,t]|((left>0)&(x[:,t]>cut))
        left -= out[:,t]
    assert not left.any()
    return out.flatten(),forced.flatten()


@torch.no_grad()
def candidates(d,seed):
    a,alt,x,z,g = inputs(d,initial(seed))
    i = torch.arange(len(a))
    gate,route = restore(seed)(x,z)
    prob = gate.softmax(1)
    action = alt[i,route.argmax(1)]
    runner = alt[i,g.gather(1,alt).argmax(1)]
    _,rate,pair = previous(seed).intervene(prefix(d),a)
    net = (pair-pair.transpose(1,2))[i,a].gather(1,alt)
    safe = rate[:,:,1].gather(1,alt)>=rate[i,a,1,None]-.02
    eligible = safe.any(1)
    score,direction = net.masked_fill(~safe&eligible[:,None],-2).max(1)
    trigger = eligible&(rate[i,a,0]>=.25)&(score>.02)
    legacy = score+3*trigger.float()
    old = alt[i,direction]
    mapping = dict(uncertain=(1-d['pre'][:,0].amax(1),runner),failure=(rate[i,a,0],runner),
                   b26=(legacy,old),gate=(prob[:,3],runner),route=(legacy,action),both=(prob[:,3],action))
    return a,alt,prob,route,{k:(v.numpy(),b.numpy()) for k,(v,b) in mapping.items()}


def anchors():
    dev = data(DEV)
    cuts = {}
    for seed in SEEDS:
        scores = candidates(dev,seed)[-1]
        cuts[str(seed)] = {k:np.quantile(v,(np.arange(60)+.5)/60).tolist() for k,(v,_) in scores.items()}
    (ROOT/'anchors.json').write_text(json.dumps(cuts,indent=2)+'\n')
    return cuts


def run(s,cuts):
    ds = [load(s,r) for r in range(R)]
    d = ds[0]
    for v in ds[1:]:
        torch.testing.assert_close(prefix(v),prefix(d))
        torch.testing.assert_close(v['pre'][:,0],d['pre'][:,0])
        torch.testing.assert_close(v['y'],d['y'])
    release = json.loads((ROOT.parent/'b25/anchors.json').read_text())
    y = d['y'].numpy()
    out = np.stack([v['out'][:,0].numpy() for v in ds])
    counts = (out.argmax(-1)==y[None,:,None]).sum(0)
    i = np.arange(N)
    blocks,records,diagnosis = {},{},[]
    with (ROOT/f'{s}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('scene seed policy original chosen truth twin class n0 n1 n2 n3 forced_change g0 g1 g2 g3 release0 release1 release2 release3'.split())
        for seed in SEEDS:
            a,alt,p,r,maps = candidates(d,seed)
            label,target = labels(torch.from_numpy(counts),a,alt)
            a,label = a.numpy(),label.numpy()
            original = counts[i,a]
            opp = label==3
            fail = original==0
            q = p[:,3].numpy()
            chosen = maps['both'][1]
            diagnosis.append(dict(auc=auc(q,opp),conditional=auc(q[fail],opp[fail]),
                                  opportunity=opp.sum().item(),all_fail=(label==1).sum().item(),
                                  weak=(label==2).sum().item(),route_if_known=(counts[i,chosen][opp]>=3).mean(),
                                  random_if_known=(target.numpy()[opp]>=3).mean()))
            records[f'prob{seed}'] = p.numpy()
            records[f'route{seed}'] = r.numpy()
            for k,(score,b) in maps.items():
                records[k+str(seed)] = np.stack([score,b],1)
            for name,limit in [('base',0)]+[(m,h) for h in BUDGETS for m in METHODS]:
                key = name+str(limit)
                if limit:
                    score,b = maps[name]
                    change,forced = quota(score,cuts[str(seed)][name],limit)
                    action = np.where(change,b,a)
                else:
                    change = forced = np.zeros(N,bool)
                    action = a
                assert np.array_equal(action!=a,change)
                v = out[:,i,action]
                guess = v.argmax(-1)
                bad = guess!=y
                accept,must = quota(v.max(-1),release[f'mean{seed}'],B//2)
                accept = accept.reshape(R,N)
                n = counts[i,action]
                features = np.column_stack([opp,opp&change,opp&(n>=3),(original>=3)&(n==0),bad.mean(0),
                                            n==0,n*(4-n)/6,2*(accept&bad).mean(0),
                                            (n==0)&(np.ptp(guess,axis=0)==0),forced,must.reshape(R,N).mean(0)])
                blocks.setdefault(key,[]).append(features.reshape(-1,B,len(FIELDS)).sum(1))
                w.writerows(zip(range(s,s+N),[seed]*N,[key]*N,a,action,y,d['twins'].int().tolist(),
                                label,*counts.T,forced.astype(int),*guess,*accept.astype(int)))
    np.savez_compressed(ROOT/f'scores{s}.npz',**records)
    result = {k:np.mean(v,0) for k,v in blocks.items()}
    np.savez(ROOT/f'blocks{s}.npz',**result)
    report = dict(prediction={k:float(np.mean([v[k] for v in diagnosis])) for k in diagnosis[0]},
                  metrics={k:metrics(v.sum(0)) for k,v in result.items()})
    (ROOT/f'{s}.json').write_text(json.dumps(report,indent=2)+'\n')
    return result


def metrics(v):
    nums = np.asarray(v,dtype=float).copy()
    nums[4:] /= N
    return dict(zip(FIELDS,nums.tolist()),coverage=v[1]/v[0],utilization=v[2]/v[0],
                direction=v[2]/max(v[1],1e-9))


def summarize(results):
    draws = np.random.default_rng(27).integers(N//B,size=(3,10000,N//B))
    averaged,samples = {},{}
    for k in results[0]:
        counts = np.stack([d[k] for d in results])
        averaged[k] = metrics(counts.sum((0,1))/3)
        boot = sum(v[ix].sum(1) for v,ix in zip(counts,draws))
        samples[k] = boot[:,2]/boot[:,0]
    contrasts = {}
    for h in BUDGETS:
        name = f'both{h}'
        for m in METHODS[:-1]:
            other = m+str(h)
            diff = samples[name]-samples[other]
            contrasts[name+'-minus-'+other] = [averaged[name]['utilization']-averaged[other]['utilization'],
                                                *np.percentile(diff,[1.25,98.75]).tolist()]
    ok = contrasts['both3-minus-b263'][1]>0 and all(averaged['both3'][k]<=averaged[m][k]
                                                   for k in FIELDS[4:8] for m in ('base0','b263'))
    result = dict(mean_per_600=averaged,intervals=contrasts,passed=ok)
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(ok,contrasts['both3-minus-b263'])


if __name__=='__main__':
    cuts = anchors()
    summarize([run(s,cuts) for s in TEST])
