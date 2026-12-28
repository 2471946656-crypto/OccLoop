"""Diagnostic only. Top choices, action separability, paired repeat ceilings and modality gains."""
import json
import csv
import numpy as np
from b30_probe import METHODS,SEEDS
from b30_bank import TEST,ROOT,MODES,N,R

M = len(TEST)*N


def read():
    def one(s):
        with np.load(ROOT/f'cache{s}.npz') as f:
            return {k:f[k] for k in f.files}
    ds = [one(s) for s in TEST]
    y,twins,a = [np.concatenate([d[k] for d in ds]) for k in ('y','twins','action')]
    pre = np.concatenate([d['pre'][:,0].argmax(1) for d in ds])==y
    hits = np.concatenate([d['out'].argmax(-1) for d in ds],1)==y[None,:,None]
    return y,twins,a,pre,hits


def center(x):
    return x-x.mean(-1,keepdims=True)


def lookahead(hits):
    # Ties share mass. Both evaluation draws are independent of the selection draws.
    rank = hits[:2].mean(0)
    mask = rank==rank.max(1,keepdims=True)
    return (hits[2:].mean(0)*mask).sum(1)/mask.sum(1)


def probes(pre,hits):
    rate = hits[:,:,:4].mean(0)
    gain = rate-pre[:,None]
    pair = rate[:,:,None]>rate[:,None,:]
    size = pair.sum((1,2))
    result = {}
    for k in METHODS:
        rows = []
        for seed in SEEDS:
            with np.load(ROOT/f'{k}{seed}.npz') as f:
                pred = f['pred'].astype(float)
                params = f['params'].item()
            delta = pred[:,:,None]-pred[:,None,:]
            win = ((delta>0)+.5*(delta==0))*pair
            score = win.sum((1,2))/size.clip(1)
            top = rate[np.arange(M),pred.argmax(1)]
            rows.append(np.column_stack([top,((pred-gain)**2).mean(1),(center(pred-gain)**2).mean(1),score]))
        result[k] = (params,np.mean(rows,0))
    return result,size>0


def analyze():
    y,twins,a,pre,hits = read()
    i = np.arange(M)
    light = hits[:,:,:4]
    rate = hits.mean(0)
    probe,mixed = probes(pre,hits)
    methods = {k:hits[:,:,j] for j,k in enumerate(MODES)}
    methods['planned'] = hits[:,i,a]
    # B25 seed 23 is frozen and does not read the additional pair.
    success = {k:h.mean(0) for k,h in methods.items()}
    success['probe'] = pre.astype(float)
    success['uniform'] = rate[:,:4].mean(1)
    success['oracle4'] = rate[:,:4].max(1)
    success['oracle8'] = rate.max(1)
    success['cross4'] = lookahead(light)
    success['cross8'] = lookahead(hits)
    success['planned_last'] = methods['planned'][2:].mean(0)
    for k,(_,v) in probe.items():
        success[k] = v[:,0]
    with (ROOT/'scenes.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['scene','truth','twin','planned_light','mixed']+list(success))
        w.writerows(zip(np.concatenate([s+np.arange(N) for s in TEST]),y,twins.astype(int),a,
                        mixed.astype(int),*success.values()))
    ix = np.random.default_rng(30).integers(20,size=(3,10000,20))
    def interval(delta):
        block = delta.reshape(3,20,30).mean(2)
        samples = np.mean([x[j].mean(1) for x,j in zip(block,ix)],0)
        return [float(delta.mean()),*np.percentile(samples,[1.25,98.75]).tolist()]
    contrasts = {}
    pairs = [(k,'repeat') for k in ('translate','baseline','time','planned')]
    pairs += [(k,'planned') for k in METHODS]+[(k,'wide') for k in ('small','cnn','pixels','fusion','hidden')]
    pairs += [('planned','uniform'),('planned','probe'),('cross4','planned_last'),('cross8','planned_last'),
              ('oracle8','oracle4'),('fusion','small'),('cnn','pixels')]
    for k,j in pairs:
        contrasts[k+'-minus-'+j] = interval(success[k]-success[j])
    result = {}
    for name,mask in [('all',np.ones(M,bool)),('distinct',~twins),('twins',twins)]+[
            (str(s),i//N==j) for j,s in enumerate(TEST)]:
        means = {k:float(v[mask].mean()) for k,v in success.items()}
        outcomes = {}
        for k,h in methods.items():
            n = h.sum(0)[mask]
            outcomes[k] = dict(repair=float((h[:,mask]&~pre[mask]).mean()),damage=float((~h[:,mask]&pre[mask]).mean()),
                               persistent=float((n==0).mean()),disagreement=float((n*(4-n)/6).mean()))
        diag = {}
        for k,(params,v) in probe.items():
            diag[k] = dict(params=params,gain_mse=float(v[mask,1].mean()),centered_mse=float(v[mask,2].mean()),
                           pair_accuracy=float(v[mask&mixed,3].mean()) if (mask&mixed).any() else None)
        first,second = [center(h[:,mask].mean(0)) for h in (light[:2],light[2:])]
        # Variance of action contrasts recurring across independent draws.
        signal = (first*second).mean()
        observed = ((first+second)**2).mean()/4
        result[name] = dict(size=int(mask.sum()),mixed=int((mixed&mask).sum()),success=means,outcomes=outcomes,
                            probes=diag,flat_centered_mse=observed,repeatable_power=signal,
                            four_draw_noise_power=observed-signal,
                            all_eight_fail=int((rate[mask].max(1)==0).sum()))
    report = dict(groups=result,contrasts=contrasts)
    (ROOT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(result['all']['success'])


if __name__=='__main__':
    analyze()
