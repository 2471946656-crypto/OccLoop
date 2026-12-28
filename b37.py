"""Frozen B36 observations, causal unlabeled filtering, separate event scoring."""
from b37_bank import ROOT,RUNS,np
from b362 import restore,route,sensor,signals,decide,torch,release,ci,csv,json
from b36 import standard,margin

NAMES = ('dp','cubic','ridge','blend','b34','b35','equal','b36','rolling',
         'memoryless','single','temporal_rule','b37')
SCENES = ('helpful','misleading','drift','abrupt','rapid')


def episodes(j):
    rng = np.random.default_rng(37100+j)
    a,b = rng.permutation(40),40+rng.permutation(40)
    start,end = (b,a) if j%2 else (a,b)
    def weave(lengths):
        cuts = np.cumsum(lengths)[:-1]
        return np.concatenate([v for pair in zip(np.split(start,cuts),np.split(end,cuts)) for v in pair])
    return (a,b,np.arange(80,160),weave([20,20]),weave(rng.permutation([2,3,4,3,4,4]*2)))


def filter_trust(w,rates=(.015,.12,.50)):
    # Two latent cue regimes. Soft observations, not calibrated likelihoods.
    rates = np.asarray(rates)
    q = np.full(len(rates),.5)
    logmass = np.zeros_like(q)
    state = 0
    records = []
    for value in w:
        pred = q*(1-rates)+(1-q)*rates
        obs = 1/(1+np.exp(-5*(float(value)-.55)))
        evidence = pred*obs+(1-pred)*(1-obs)
        q = pred*obs/evidence
        logmass = .90*logmass+np.log(evidence)
        mass = np.exp(logmass-logmass.max())
        mass /= mass.sum()
        posterior = float(q@mass)
        current = 1 if posterior>=.8 else -1 if posterior<=.2 else state
        alarm = current if state and current!=state else 0
        state = current
        # No retained evidence when hazard is 0.5. Limit exposure to stale priors.
        retention = float((1-2*rates)@mass)
        weight = (1-retention)*value+retention*.68*posterior
        records.append((posterior,retention,weight,alarm))
    return np.array(records)


def temporal(raw,nets,coeff):
    pred,conf,w = decide(raw,nets,coeff)
    cols = [0,1,2,3,4,5,6,8]
    preds,confs = [pred[:,cols]],[conf[:,cols]]
    w = w[:,1]
    trace = filter_trust(w)
    # Memoryless includes the same score transformation with a flat prior.
    now = 1/(1+np.exp(-5*(w-.55)))
    instant = .68*now
    for mix in (route(w),instant,filter_trust(w,(.12,))[:,2]):
        score = mix[:,None]*raw[1]+(1-mix[:,None])*raw[2]
        preds.append(score.argmax(1))
        confs.append(score.max(1))
    # Extra traditional control: same filter on agreement of motion and cubic rankings.
    _,_,_,_,c,h,m = raw
    agree = (standard(c)*standard(m)).mean(1)
    r = filter_trust((1+agree)/2)[:,2,None]
    s = (1-r)*standard(h)+r*standard(m)
    preds.append(s.argmax(1))
    confs.append(margin(s))
    mix = trace[:,2,None]
    s = mix*raw[1]+(1-mix)*raw[2]
    preds.append(s.argmax(1))
    confs.append(s.max(1))
    return np.column_stack(preds),np.column_stack(confs),np.column_stack([w,trace])


def events(scene,mix,alarm):
    if scene=='drift':
        windows = [(20,65,int(np.sign(mix[0]-mix[-1])))]
    else:
        width = 2 if scene=='rapid' else 5
        windows = [(i,i+width,int(np.sign(mix[i-1]-mix[i]))) for i in np.where(np.diff(mix)!=0)[0]+1]
    delays = []
    for start,stop,direction in windows:
        hits = np.where(alarm[start:stop]==direction)[0]
        if len(hits):
            delays.append(int(hits[0]))
    return len(windows),int(np.count_nonzero(alarm)),delays


def observations(j):
    with np.load(ROOT/f'run{j}.npz') as f:
        z,x,y,seed,mix = [f[k] for k in ('observed','centers','label','seed','mix')]
    t,p = sensor(x,2,17000000+j,True)
    return (z[...,:2].mean(2).astype(float),t,p),y,seed,mix


def summary(scene,rows):
    err,kept,trace,mix = map(np.stack,zip(*rows))
    totals = err.sum(1)
    matched = (err*kept).sum(1)
    result = {}
    for i,name in enumerate(NAMES):
        result[name] = dict(errors=int(totals[:,i].sum()),wrong90=int(matched[:,i].sum()),
                            saved=ci(totals[:,i]-totals[:,-1]),saved90=ci(matched[:,i]-matched[:,-1]))
    a = [events(scene if scene!='stable' else 'helpful',m,t[:,-1]) for m,t in zip(mix,trace)]
    expected = sum(x[0] for x in a)
    emitted = sum(x[1] for x in a)
    delays = [v for x in a for v in x[2]]
    result['detector'] = dict(expected=expected,alarms=emitted,hits=len(delays),misses=expected-len(delays),
                              other=emitted-len(delays),median_delay=float(np.median(delays)) if delays else None,
                              mean_retention=float(trace[:,:,2].mean()))
    result['utility'] = {}
    for name in ('b36','memoryless','rolling'):
        ref = err[:,:,NAMES.index(name)]
        result['utility'][name] = dict(rescued=int((ref&~err[:,:,-1]).sum()),broken=int((~ref&err[:,:,-1]).sum()))
    return result


def main():
    torch.set_num_threads(2)
    experts,nets,cal = restore()
    groups = {key:[] for key in SCENES}
    with (ROOT/'decisions.csv').open('w',newline='') as f,(ROOT/'trace.csv').open('w',newline='') as g:
        out,log = csv.writer(f),csv.writer(g)
        out.writerow('run scene step seed truth method pred confidence matched'.split())
        log.writerow('run scene step seed mix trust posterior retention weight alarm'.split())
        for j in range(RUNS):
            obs,y,seed,mix = observations(j)
            raw = signals(obs,experts)
            np.savez_compressed(ROOT/f'obs{j}.npz',ticks=obs[1],points=obs[2],features=raw[0],left=raw[1],right=raw[2])
            for key,idx in zip(SCENES,episodes(j)):
                pred,c,trace = temporal(tuple(a[idx] for a in raw),nets,cal['coeff'])
                keep = np.apply_along_axis(release,0,c)
                n = len(idx)
                groups[key].append((pred!=y[idx,None],keep,trace,mix[idx]))
                log.writerows(zip([j]*n,[key]*n,range(n),seed[idx],mix[idx],*trace.T))
                for i,name in enumerate(NAMES):
                    out.writerows(zip([j]*n,[key]*n,range(n),seed[idx],y[idx],[name]*n,
                                      pred[:,i],c[:,i],keep[:,i].astype(int)))
    report = {k:summary(k,v) for k,v in groups.items()}
    # Keep both stationary streams in one cluster for paired intervals.
    merged = [tuple(np.concatenate([x,y]) for x,y in zip(a,b))
              for a,b in zip(groups['helpful'],groups['misleading'])]
    both = summary('stable',merged)
    both['detector'] = {'alarms':sum(report[s]['detector']['alarms'] for s in SCENES[:2]),'expected':0}
    report['stable'] = both
    for k,r in report.items():
        print(k,[r[m]['errors'] for m in NAMES],r['detector'],r['utility']['b36'])
    (ROOT/'results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
