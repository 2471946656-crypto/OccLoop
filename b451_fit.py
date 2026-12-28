"""Train once on clean turns. The 200 calibration carriers were never used in fitting."""
import json
import numpy as np
from b451_grid import BASE,FOLDS,file
from b451_policy import collect,infer,RATIOS,calibrate,METHODS


def read(split):
    rows = []
    labels = []
    for j in range(FOLDS[split]):
        with np.load(file(split,j)) as f:
            rows.append(collect(f['restored']))
            labels.append(f['truth'])
    return tuple(map(np.concatenate,zip(*rows))),np.concatenate(labels)


def train(cache,y):
    dp,_,features,valid = cache
    anti = ((dp[:,:,7:].argmin(3)!=y[:,None,None,None])|~valid[:,:,7:,None]).sum((0,1,2))
    index = anti.argmin()
    a = features[valid]
    b = np.broadcast_to(y[:,None,None],valid.shape)[valid]
    mu = a.mean((0,1))
    sd = np.maximum(a.std((0,1)),1e-6)
    normalized = (a-mu)/sd
    rng = np.random.default_rng(45105)
    pars = [rng.normal(0,.18,(a.shape[2],16)),np.zeros(16),rng.normal(0,.18,(16,1))]
    s = [np.zeros_like(z) for z in pars]
    v = [z.copy() for z in s]
    # Shared scalar logit for each candidate. One fit, no early stopping or test-based selection.
    for step in range(1,1201):
        j = rng.integers(len(a),size=256)
        x = normalized[j]
        w,bias,h = pars
        feat = np.tanh(x@w+bias)
        scores = (feat@h)[...,0]
        probs = np.exp(scores-scores.max(1,keepdims=True))
        probs /= probs.sum(1,keepdims=True)
        probs[np.arange(len(j)),b[j]] -= 1
        d = probs[...,None]/len(j)
        g = (1-feat**2)*d*h[:,0]
        grads = [x.reshape(-1,len(mu)).T@g.reshape(-1,16),
                 g.sum((0,1)),feat.reshape(-1,16).T@d.reshape(-1,1)]
        for k,grad in enumerate(grads):
            s[k] = .9*s[k]+.1*grad
            v[k] = .999*v[k]+.001*grad**2
            pars[k] -= .004*(s[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1.e-8)
    return dict(index=index,mu=mu,sd=sd,w=pars[0],b=pars[1],h=pars[2]),anti


def main():
    cfg,counts = train(*read('train'))
    cache,y = read('cal')
    z = infer(cache,cfg)
    cal = calibrate(z,y)
    rank = int(np.ceil((len(y)+1)*.95))
    cuts = {k:float(np.sort(v)[rank-1]) for k,v in cal.items()}
    cfg.update(cuts)
    np.savez_compressed(BASE/'frozen.npz',**cfg)
    np.savez_compressed(BASE/'calibration.npz',**cal)
    stats = dict(train=320,cal=len(y),rank=rank,grid=RATIOS,development_errors=counts.tolist(),
                 ratio=RATIOS[cfg['index']],cuts=cuts,parameters=sum(cfg[k].size for k in ('w','b','h')),
                 cal_errors={k:int((z[k][:,:,7].argmin(-1)!=y[:,None]).sum()) for k in METHODS})
    print(stats)
    (BASE/'fit.json').write_text(json.dumps(stats,indent=1)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
