"""Causal trust smoothing across recently completed jobs, no label updates."""
from b36 import (np,torch,ROOT,Trust,load,observe,signals,decide,sensor,previous,
                 models,release,NAMES,MODES,json,csv,ci)

KEYS = (*NAMES[:7],'trust','hard','rolling')
CONDITIONS = (*MODES,'ordinary')


def route(w,history=True):
    weights = []
    for j,now in enumerate(w):
        if history and j<4:
            weights.append(now)
            continue
        r = w[max(0,j-8):j+1].mean() if history else now
        weights.append(0. if r<.55 else .5 if r<=.76 else 1.)
    return np.array(weights)


def restore():
    nets = []
    for state in torch.load(ROOT/'trust.pt',weights_only=True):
        m = Trust()
        m.load_state_dict(state)
        nets.append(m.eval())
    cal = json.loads((ROOT/'calibration.json').read_text())
    return (*previous(),models()[1]),nets,cal


def order(j,fast=False):
    rng = np.random.default_rng(36200+j)
    if fast:
        return rng.permutation(100)
    return np.concatenate([25*m+rng.permutation(25) for m in rng.permutation(4)])


def scores(raw,nets,coeff,idx):
    pred,c,w = decide(tuple(a[idx] for a in raw),nets,coeff)
    ids = [*range(7),8]
    preds,conf = [pred[:,ids]],[c[:,ids]]
    for history in (False,True):
        mix = route(w[:,1],history)[:,None]
        prob = mix*raw[1][idx]+(1-mix)*raw[2][idx]
        preds.append(prob.argmax(1)[:,None])
        conf.append(prob.max(1)[:,None])
    return np.column_stack(preds),np.column_stack(conf),w[:,1]


def calibrate(experts,nets,cal):
    # Four streams of 100. Sibling conditions use disjoint groups within a stream.
    raw = tuple(map(np.concatenate,zip(*[signals(observe(load(b),b),experts)
                                         for b in (1400000,1500000)])))
    confs = []
    for j in range(4):
        idx = np.concatenate([3*((np.arange(25)+25*(m+j))%120)+m for m in range(3)]+
                             [360+25*j+np.arange(25)])
        confs.append(scores(raw,nets,cal['coeff'],idx[order(50+j)])[1][:,-2:])
    return np.r_[[cal['cuts'][n] for n in KEYS[:-2]],np.sort(np.concatenate(confs),axis=0)[39:41].mean(0)]


def stream(j):
    with np.load(ROOT/f'run{j}.npz') as f:
        z,x,y,seed = [f[k] for k in ('observed','centers','label','seed')]
    t,p = map(np.concatenate,zip(*[sensor(x[i*25:(i+1)*25],2,4000000+j*4+i,i!=3) for i in range(4)]))
    return (z[...,:2].mean(2).astype(float),t,p),y,seed


def main():
    torch.set_num_threads(2)
    experts,nets,cal = restore()
    cuts = calibrate(experts,nets,cal)
    report = {'cuts':dict(zip(KEYS,cuts))}
    banks = []
    for j in range(12):
        obs,y,seed = stream(j)
        banks.append((signals(obs,experts),y,seed))
    with (ROOT/'stream.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow('order run step seed mode truth trust weight method pred confidence online matched'.split())
        for fast in (False,True):
            name = 'shuffled' if fast else 'block'
            rows = []
            for j,(raw,y,seed) in enumerate(banks):
                idx = order(j,fast)
                pred,c,w = scores(raw,nets,cal['coeff'],idx)
                rows.append((pred,c,w,route(w),idx//25,y[idx],seed[idx]))
            pred,c,w,weight,mode,y,seed = map(np.concatenate,zip(*rows))
            keep = c>=cuts
            err = (pred!=y[:,None]).astype(int)
            matched = np.zeros_like(keep)
            result = {}
            for m,key in enumerate(CONDITIONS):
                mask = mode==m
                matched[mask] = np.apply_along_axis(release,0,c[mask])
                result[key] = dict(zip(KEYS,(matched[mask]*err[mask]).sum(0).tolist()))
            start = np.arange(len(y))%25<5
            totals = {}
            for i,k in enumerate(KEYS):
                out.writerows(zip([name]*len(y),np.arange(len(y))//100,np.arange(len(y))%100,seed,
                                  np.array(CONDITIONS)[mode],y,w,weight,[k]*len(y),pred[:,i],c[:,i],
                                  keep[:,i].astype(int),matched[:,i].astype(int)))
                totals[k] = dict(forced=int(err[:,i].sum()),released=int(keep[:,i].sum()),
                                 wrong=int((keep[:,i]*err[:,i]).sum()),
                                 saved=ci((err[:,i]-err[:,-1]).reshape(12,100).sum(1)))
                if not fast:
                    totals[k]['first5'] = int(err[start,i].sum())
                    totals[k]['later'] = int(err[~start,i].sum())
                    switch = start & (np.arange(len(y))%100>=25)
                    totals[k]['post_switch'] = int(err[switch,i].sum())
            result['totals'] = totals
            report[name] = result
            print(name,result['aligned'],result['decoy'],result['ordinary'],flush=True)
            print({k:totals[k] for k in ('trust','hard','rolling')},flush=True)
    (ROOT/'stream.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
