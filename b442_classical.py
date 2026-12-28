"""Extended classical grid, added before any test rendering because both optima hit an edge."""
from math import log
import json
import numpy as np
import torch
from b442_cal import errors, read, FIT, OUT
from b442_path import BUNDLE, K, local, prior

SCALES = (.10,.18,.30,.45,.55,.65,.9,1.2,1.6,2.5)
LATERAL = (.125,.25,.5,1.,2.,4.,8.,16.,32.,64.,128.)
MODES = ('shared','separate','joint')


def grid(c):
    _,raw = local(c)
    y = -.5*torch.from_numpy((raw[:,:,3]/.055)**2)[:,BUNDLE].sum(2)
    yscore = y[None]*torch.tensor(LATERAL)[:,None,None]
    preds = []
    for scale in SCALES:
        p = torch.from_numpy(prior(raw,scale,0.))
        shared = torch.logsumexp(p[:,BUNDLE].sum(2),-1)-log(K)
        separate = (torch.logsumexp(p,-1)-log(K))[:,BUNDLE].sum(2)
        for mode,x in zip(MODES,[shared,separate,torch.logaddexp(shared,separate)-log(2.)]):
            full = (x[None]+yscore).reshape(len(LATERAL),len(c),6,36)
            preds.extend(torch.logsumexp(full,-1).argmax(-1).numpy())
    return np.stack(preds,1).astype('i1')


def main():
    torch.set_num_threads(2)
    row = read(FIT)
    pred = np.concatenate([grid(row['c'][i:i+256]) for i in range(0,len(row['c']),256)])
    all_keys = [(s,l,m) for s in SCALES for m in MODES for l in LATERAL]
    order = sorted([*errors(a,row['y'],row['valid']),k] for a,k in zip(pred.T,all_keys,strict=True))
    print('expanded grid',len(order),order[0])
    (OUT/'expanded.json').write_text(json.dumps(order,indent=2)+'\n')


if __name__=='__main__':
    main()
