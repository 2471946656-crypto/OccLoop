"""Shared-path-family diagnostic of sensitivity to horizontal velocity cues."""
from b34 import sensor,predict,memory,Gate,torch,json,csv,NAMES,ROOT,np
from b34_bank import sample,render,PERM,GRID,cameras,extract,Path,sys,ProcessPoolExecutor,centers
from b31_scene import bounds

MODES = ('neutral','aligned','decoy')


def cue(p,k):
    q = p.copy()
    x0,x1 = p[:2]
    q[2] += .22*(x1[PERM[k].argsort()]-x0)
    q[3] += .40*(x1-x0[PERM[k]])
    return q


def triple(seed):
    rng = np.random.default_rng(seed+3700000)
    y = rng.integers(6)
    decoy = (y+rng.integers(1,6))%6
    for attempt in range(100):
        source = seed+attempt*1000
        p,_,_ = sample(source,1,True)
        params = np.stack([p,cue(p,y),cue(p,decoy)])
        if all(bounds(q,PERM[y])[0] for q in params):
            return source,y,decoy,params
    raise ValueError(seed)


def build(job):
    j,edge = job
    h = cameras(edge)
    inv = np.linalg.inv(h)
    rows = []
    for seed in range(500000+j*60,500060+j*60):
        source,y,decoy,params = triple(seed)
        obs,x,frames = [],[],[]
        for p in params:
            main = render(seed,p,PERM[y],True,h,True)
            extra = render(seed,p,PERM[y],True,h,True,GRID)
            obs.append(extract(main,h))
            x.append([centers(pair,inv) for pair in extra])
            frames.append(np.concatenate([main,extra]))
        rows.append((seed,source,y,decoy,params,obs,x,frames))
    keys = 'seed source label decoy params observed centers frames'.split()
    np.savez_compressed(ROOT/f'speed{j}.npz',hom=h,**dict(zip(keys,map(np.stack,zip(*rows)))))


def interval(x):
    means = np.random.default_rng(342).choice(x,(10000,len(x))).mean(1)
    return [float(x.mean()),*np.percentile(means,[1.25,98.75]).tolist()]


def audit():
    rows = []
    for j in range(6):
        with np.load(ROOT/f'speed{j}.npz') as f:
            rows.append([f[k] for k in ('seed','label','decoy','observed','centers')])
    seeds,y,decoy,z,x = map(np.concatenate,zip(*rows))
    z = z[...,:2].mean(3).astype(float)
    net = memory()
    gate = Gate()
    gate.load_state_dict(torch.load(ROOT/'gate.pt',weights_only=True))
    gate.eval()
    cuts = np.array(json.loads((ROOT/'cuts.json').read_text()))[2]
    results = {}
    errs = []
    with (ROOT/'speed.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow('seed mode truth decoy ticks dp_weight method pred confidence released'.split())
        for m,mode in enumerate(MODES):
            t,p = sensor(x[:,m],2,500000)
            pred,c,w = predict(net,gate,z[:,m],t,p)
            keep = c>=cuts
            err = pred!=y[:,None]
            errs.append(err.astype(int))
            stats = {}
            for j,name in enumerate(NAMES):
                stats[name] = dict(forced=int(err[:,j].sum()),decoy=int((pred[:,j]==decoy).sum()),
                                   released=int(keep[:,j].sum()),wrong=int((err[:,j]&keep[:,j]).sum()))
                out.writerows(zip(seeds,[mode]*len(y),y,decoy,(2**t).sum(1),w,[name]*len(y),
                                  pred[:,j],c[:,j],keep[:,j].astype(int)))
            stats['mean_dp_weight'] = float(w.mean())
            results[mode] = stats
    delta = errs[2]-errs[1]
    results['decoy_minus_aligned'] = {name:interval(delta[:,j]) for j,name in enumerate(NAMES)}
    results['gate_minus_dp_change'] = interval(delta[:,3]-delta[:,0])
    print(results)
    (ROOT/'speed.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(build,[(j,Path(sys.argv[1])) for j in range(6)]))
    audit()
