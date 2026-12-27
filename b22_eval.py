"""Cost-matched sequential replay with and without a release mandate."""
import csv
import itertools
import json
import numpy as np
from b213 import quota
from b22_model import paths,labels,SEEDS,ROOT,B,posterior,allocate

TESTS = (242000,243000,244000)


def anchors(c):
    return np.quantile(c,(np.arange(8)+.5)/8).tolist()


def tune():
    data = paths(241000)
    y,_ = labels(241000)
    conf = data['rank'].numpy()
    cfg = dict(rule=anchors(conf))
    probs = [posterior(data,i) for i in SEEDS]
    def evaluate(policy):
        losses = []
        for p in probs:
            c = p.max(2)
            idx = allocate(c,policy)[0]
            chosen = p[np.arange(len(y)),idx]
            bad = chosen.argmax(1)!=y
            # Development objective prioritizes incorrect releases over total errors.
            order = chosen.max(1).argsort()[::-1]
            losses.append(2*bad[order[:len(y)//2]].sum()+bad.sum())
        return sum(losses)
    grid = list(itertools.product([.22,.35,.5,.65],[.85,.93,.98],[.76,.88,.96],[.15,.4,.7]))
    policy = min(grid,key=evaluate)
    cfg['policy'] = policy
    for seed,p in zip(SEEDS,probs):
        idx = allocate(p.max(2),policy)[0]
        select = p[np.arange(len(y)),idx]
        cfg[str(seed)] = dict(dynamic=anchors(select.max(1)),uniform=anchors(p[:,1].max(1)))
        print(seed,policy,np.bincount(idx,minlength=3),flush=True)
    (ROOT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')


def interval(values):
    draws = np.random.default_rng(22).choice(values,(10000,len(values))).mean(1)
    return [float(values.mean()),*np.percentile(draws,[1.25,98.75]).tolist()]


def run(s,allocator=allocate,prefix=""):
    cfg = json.loads((ROOT/f'{prefix}config.json').read_text())
    data = paths(s)
    y,twin = labels(s)
    n = len(y)
    ix = np.arange(n)
    stats,blocks = {},{}
    with (ROOT/f'{prefix}{s}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['seed','method','truth','twin','flash1','flash2','extra','forced_extra',
                    'guess','confidence','accept','forced_accept','threshold95','latest','prior','p0','p1','p2'])
        def add(name,count,forced,pred,conf,anchor,stage=None):
            release,mandatory = quota(conf,anchor)
            rule = stage is None
            act = data['actions'].numpy()
            first = data['rule_action'].numpy() if rule else np.where(count>0,act[:,0],-1)
            second = np.where(count==2,act[:,1],-1)
            latest = pred if rule else data['scores'].numpy()[ix,count].argmax(1)
            prior = pred if rule else stage[ix,np.maximum(0,count-1)].argmax(1)
            bad = pred!=y
            allow = (conf>=.95) if not rule else np.zeros(n,bool)
            allow = allow.astype(bool)
            blocks[name] = np.stack([((bad&release).reshape(-1,B).mean(1)*2),bad.reshape(-1,B).mean(1)],1)
            def detail(mask):
                return [int(mask.sum()),int(bad[mask].sum()),int(twin[mask].sum())]
            stats[name] = dict(flash=np.bincount(count,minlength=3).tolist(),forced_extra=int(forced.sum()),
                               quota=detail(release),all=detail(np.ones(n,bool)),forced=detail(mandatory),
                               voluntary=detail(allow) if not rule else None,
                               latest_wrong=int((latest!=y).sum()),kept=int(((pred==prior)&(latest!=pred)).sum()),
                               by_budget=[detail(count==i) for i in range(3)])
            for i in ix:
                confidence = ['']*3
                if not rule:
                    for j in range(count[i]+1):
                        confidence[j] = float(stage[i,j].max())
                w.writerow([s+i,name,y[i],int(twin[i]),first[i],second[i],count[i],forced[i],pred[i],
                            float(conf[i]),int(release[i]),int(mandatory[i]),int(allow[i]) if not rule else '',
                            latest[i],prior[i],*confidence])
        once = np.ones(n,int)
        zero = np.zeros(n,int)
        add('rule',once,zero,data['rule'].numpy().argmax(1),data['rank'].numpy(),cfg['rule'])
        for seed in SEEDS:
            k = str(seed)
            p = posterior(data,seed)
            counts,forced = allocator(p.max(2),cfg['policy'])
            for name,num,must in [('dynamic',counts,forced),('uniform',once,zero)]:
                chosen = p[ix,num]
                add(name+k,num,must,chosen.argmax(1),chosen.max(1),cfg[k][name],p)
    def keys(name):
        return [name] if name=='rule' else [name+str(i) for i in SEEDS]
    def mean(name):
        return np.mean([blocks[k] for k in keys(name)],0)
    summary = {}
    for name in ['dynamic','uniform','rule']:
        summary[name] = {j:np.mean([stats[k][j] for k in keys(name)],axis=0).tolist()
                         for j in stats[keys(name)[0]] if stats[keys(name)[0]][j] is not None}
    paired = {name:[interval(v) for v in (mean(name)-mean('dynamic')).T] for name in ['uniform','rule']}
    out = dict(counts=stats,summary=summary,paired=paired)
    (ROOT/f'{prefix}{s}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(s,{k:v['quota'] for k,v in summary.items()},paired['uniform'][0],flush=True)


if __name__=='__main__':
    tune()
    for s in TESTS:
        run(s)
