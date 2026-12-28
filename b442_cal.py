"""Classical full-path control and constrained calibration. No test data access."""
from itertools import product
import argparse
import json
import numpy as np
import torch

from b44_model import Ranking, errors, posterior, values, calibrate
from b442_dev import OUT, read, FIT, CAL
from b442_train import RUNS
from b442_path import Paths, local, prior, combine, infer

GRID = list(product((.65,.9,1.2,1.6),(.25,.5,1.,2.,4.),('shared','separate','joint')))


def restore(name):
    meta = json.loads((OUT/(name+'.json')).read_text())
    net = Ranking(len(meta['mu']),'full') if name=='rank' else Paths(meta['kind'])
    net.load_state_dict(torch.load(OUT/(name+'.pt'),weights_only=True,map_location='cpu'))
    return net.eval(),meta


def kinetic(c,grid,hard=False):
    _,raw = local(c)
    scale,lateral,mode = grid
    return combine(torch.from_numpy(prior(raw,scale,lateral)),mode,hard).numpy()


def search():
    # Geometry only. All 60 settings see the same earlier jobs as the network.
    train = read(FIT)
    preds = []
    for i in range(0,len(train['c']),320):
        _,raw = local(train['c'][i:i+320])
        labels = []
        for scale,lat in product((.65,.9,1.2,1.6),(.25,.5,1.,2.,4.)):
            z = torch.from_numpy(prior(raw,scale,lat))
            for mode in ('shared','separate','joint'):
                labels.append(combine(z,mode).argmax(1).numpy())
        preds.append(np.stack(labels,1))
    candidates = []
    for setting,choice in zip(GRID,np.concatenate(preds).T,strict=True):
        candidates.append([*errors(choice,train['y'],train['valid']),setting])
    candidates.sort()
    print('classical',candidates[0],flush=True)
    (OUT/'classical.json').write_text(json.dumps(candidates,indent=2)+'\n')


def columns(modes,rank,cost):
    def center(z):
        z = z.astype('d')
        return (z-z.max(1,keepdims=True)).clip(-12,0)
    acceleration = cost[:,:,-2:]
    scaled = -np.log1p(acceleration-acceleration.min(1,keepdims=True))
    return np.stack([center(modes),center(rank),scaled[:,:,0],scaled[:,:,1]],-1)


def estimate(x,y,weight=.002):
    """Nonnegative regularized multinomial logistic regression with four coefficients."""
    x = x.astype(float)
    n = len(y)
    target = np.eye(6)[y]
    def score(w):
        z = (x*w).sum(2)
        p = posterior(z,1.)
        nll = -np.mean(np.log(p[np.arange(n),y].clip(min=1e-100)))
        return nll+.5*weight*np.dot(w,w),p
    w = np.zeros(x.shape[-1])
    for step in range(60):
        loss,p = score(w)
        grad = ((p-target)[...,None]*x).sum(1).mean(0)+weight*w
        xc = x-(p[...,None]*x).sum(1,keepdims=True)
        hess = np.einsum('nci,ncj,nc->ij',xc,xc,p)/n+weight*np.eye(len(w))
        trial = w.copy()
        for _ in range(25):
            for i in range(len(w)):
                g = grad[i]+hess[i]@(trial-w)
                trial[i] = max(0.,trial[i]-g/hess[i,i])
        if np.max(abs(trial-w))<1e-8:
            break
        while score(trial)[0]>loss+1e-12:
            trial = (trial+w)/2
        w = trial
    return w.tolist()


def mix(x,w):
    return posterior((x*np.asarray(w)).sum(2),1.)


def fit():
    cal = read(CAL)
    valid = cal['valid']
    y = cal['y'][valid]
    nets,meta = restore('rank')
    rank = values(cal['score'],nets,meta)
    params = dict(rank=calibrate(cal,rank))
    for name in RUNS:
        if name=='rank':
            continue
        net,_ = restore(name)
        z = infer(net,cal['c'])
        cols = columns(z,rank,cal['score'])
        w = estimate(cols[valid],y)
        wsolo = estimate(cols[valid,:,:1],y)
        parameters = dict(w=w,solo=wsolo)
        if name=='joint':
            parameters.update(without_dp=estimate(cols[valid,:,:2],y))
            for key,mode,hard in [('hard',None,True),('shared_path','shared',False),
                                  ('separate_path','separate',False)]:
                q = infer(net,cal['c'],mode,hard)
                x = columns(q,rank,cal['score'])
                parameters[key] = estimate(x[valid],y)
        params[name] = parameters
        print(name,np.round(w,4),errors(mix(cols,w).argmax(1),cal['y'],valid),flush=True)
    (OUT/'calibration.json').write_text(json.dumps(params,indent=2)+'\n')


if __name__=='__main__':
    torch.set_num_threads(2)
    cli = argparse.ArgumentParser()
    cli.add_argument('mode',choices=['classical','learned','all'])
    mode = cli.parse_args().mode
    if mode!='learned':
        search()
    if mode!='classical':
        fit()
