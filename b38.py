"""Commit first, validate later, and only use a completed audit on subsequent jobs."""
from b38_bank import ROOT,RUNS,ODD,FUTURE,np
from b37 import torch,restore,sensor,signals,temporal,episodes,SCENES,ci,csv,json
from b33_dp import smooth

FIELDS = ('truth','history','instant','b37','primary','revised','odd_dp','seven_dp','no_future',
          'no_consensus','accepted','utility','isolated','freeze','resume','future_ok','views_ok',
          'initial_dp','cubic','ridge')


def initial(j):
    with np.load(ROOT/f'run{j}.npz') as f:
        z = f['observed'][...,:2].mean(2).astype(float)
        t,p = sensor(f['centers'],2,17000000+j,True)
    return z,t,p


def witness(obs,j,degraded,drop=False):
    z,t,p = obs
    with np.load(ROOT/f'extra{j}.npz') as f:
        delayed,tail = f['audit'],f['after']
    rng = np.random.default_rng(53000000+j)
    sigma,bound = (.024,.055) if degraded else (.010,.015)
    drift = rng.uniform(-bound,bound,(len(z),1,1,1,2))
    delayed += sigma*rng.normal(size=delayed.shape)+drift*(ODD/8)[None,:,None,None,None]
    tail += sigma*rng.normal(size=tail.shape)+drift
    projected = z[:,None,None,-1]+(FUTURE-1.6)[None,:,None,None,None]*10*(z[:,None,None,-1]-z[:,None,None,-2])
    future_rms = np.sqrt(((tail-projected)**2).mean((1,2,3,4)))
    ticks = np.tile(ODD,(len(z),1))
    if drop:
        lost = np.random.default_rng(73000000+j).integers(4,size=len(z))
        keep = np.arange(4)!=lost[:,None]
        delayed = delayed[keep].reshape(len(z),3,2,3,2)
        ticks = ticks[keep].reshape(len(z),3)
    stereo_rms = np.sqrt(((delayed[:,:,0]-delayed[:,:,1])**2).mean((1,2,3)))
    assert np.isfinite(delayed).all()
    avg = delayed.mean(2)
    scores = np.stack([smooth(z,ticks,v) for v in (avg,delayed[:,:,0],delayed[:,:,1])],1)
    best = scores.argmin(2)
    a,b = np.sort(scores[:,0])[:,:2].T
    margin = (b-a)/np.maximum(b,1e-10)
    views = (best==best[:,:1]).all(1)&(stereo_rms<=.06)
    future = future_rms<=.04
    all_t = np.column_stack([t,ticks])
    idx = all_t.argsort(1)
    all_p = np.take_along_axis(np.concatenate([p,avg],1),idx[:,:,None,None],axis=1)
    joint = smooth(z,np.sort(all_t,axis=1),all_p)
    return dict(audit_ticks=ticks,odd=best[:,0],seven=joint.argmin(1),margin=margin,views=views,future=future,
                stereo_rms=stereo_rms,future_rms=future_rms,scores=scores,all_cost=joint,
                delayed=delayed,tail=tail)


def process(pred,audit):
    # The rolling branch is always computed in shadow, even when disconnected.
    # No new observation changes the primary output of the same job.
    frozen = False
    recent = []
    rows = []
    for i in range(len(pred)):
        history,instant = pred[i,8:10]
        primary = instant if frozen else history
        odd = audit['odd'][i]
        views,future = audit['views'][i],audit['future'][i]
        gap = audit['margin'][i]>=.10
        accepted = views and future and gap
        utility = int(history==odd)-int(instant==odd) if accepted else 0
        recent = (recent+[utility])[-9:]
        freeze = not frozen and sum(recent)<=-2
        resume = frozen and sum(recent)>=2
        rows.append([history,instant,pred[i,-1],primary,odd if accepted else primary,odd,
                     audit['seven'][i],odd if views and gap else primary,
                     odd if future and gap else primary,accepted,utility,frozen,freeze,resume,
                     future,views,*pred[i,:3]])
        if freeze or resume:
            frozen = freeze
            recent = []
    return np.array(rows,dtype=int)


def report(rows):
    data = dict(zip(FIELDS,np.stack(rows).transpose(2,0,1)))
    y = data['truth']
    err = {k:(data[k]!=y).astype(int) for k in (*FIELDS[1:10],*FIELDS[-3:])}
    first,late = err['primary'],err['revised']
    flag = data['primary']!=data['revised']
    good = flag&(first==1)
    accept = data['accepted'].astype(bool)
    actual = err['instant']-err['history']
    est = data['utility']
    saved = lambda x: ci(x.sum(1))
    precision = good.sum()/max(1,flag.sum())
    return dict(n=y.size,errors={k:int(e.sum()) for k,e in err.items()},
                counts={k:int(data[k].sum()) for k in ('accepted','isolated','freeze','resume','future_ok','views_ok')},
                flagged=int(flag.sum()),precision=float(precision),recall=float(good.sum()/max(1,first.sum())),
                fixed=int((first>late).sum()),spoiled=int((first<late).sum()),
                still_wrong=int((good&(late==1)).sum()),pseudo_wrong=int((accept&(err['odd_dp']==1)).sum()),
                attribution={k:dict(actual=int((actual==v).sum()),estimated=int((est==v).sum()),
                                    confirmed=int(((actual==v)&(est==v)).sum())) for k,v in [('help',1),('harm',-1)]},
                saved_revision=saved(first-late),saved_primary=saved(err['history']-first),
                saved_vs_odd=saved(err['odd_dp']-late),saved_vs_seven=saved(err['seven_dp']-late))


def main():
    torch.set_num_threads(2)
    experts,nets,cal = restore()
    groups = {noise:{s:[] for s in SCENES} for noise in ('nominal','degraded')}
    with (ROOT/'jobs.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['noise','run','scene','step','seed',*FIELDS])
        for j in RUNS:
            obs = initial(j)
            raw = signals(obs,experts)
            sequences = [(key,idx,temporal(tuple(a[idx] for a in raw),nets,cal['coeff'])[0])
                         for key,idx in zip(SCENES,episodes(j))]
            archive = dict(ticks=obs[1],points=obs[2],left=raw[1],right=raw[2])
            for noise,group in groups.items():
                audit = witness(obs,j,noise=='degraded')
                archive.update({noise+'_'+k:v for k,v in audit.items()})
                for key,idx,pred in sequences:
                    decisions = process(pred,{k:v[idx] for k,v in audit.items()})
                    with np.load(ROOT/f'run{j}.npz') as truth:
                        y,seed = truth['label'][idx],truth['seed'][idx]
                    rows = np.column_stack([y,decisions])
                    group[key].append(rows)
                    out.writerows(([noise,j,key,i,s,*r] for i,(s,r) in enumerate(zip(seed,rows))))
            np.savez_compressed(ROOT/f'checks{j}.npz',**archive)
    for noise,group in groups.items():
        group['stable'] = [np.concatenate([a,b]) for a,b in zip(group['helpful'],group['misleading'])]
        stats = {key:report(rows) for key,rows in group.items()}
        for k in ('stable','drift','abrupt','rapid'):
            r = stats[k]
            print(noise,k,r['errors'],r['counts'],r['saved_primary'],r['saved_revision'],round(r['precision'],3))
        (ROOT/f'{noise}.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':
    main()
