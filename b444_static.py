"""Strengthen the constant-weight baseline using a prespecified fitting-only coordinate search."""
import json
import numpy as np
from b444_dev import load
from b444_mix import representation,restore,predict,NAMES,OUT
from b444_train import weights


def pool_probs(f,lp):
    return np.einsum('ijk,k->ij',lp,f)


def loss(p,y,w):
    return float((w*(p.argmax(1)!=y)).mean())


def train():
    dev = load('fit')
    cfg = json.loads((OUT/'controls.json').read_text())
    _,_,lp = representation(dev['logit'],cfg)
    probs = np.exp(lp)
    w = weights(dev)
    y = dev['label']
    fixed = np.array(cfg['fixed'])
    gate,meta = restore('gate')
    avg = predict(dev,gate,meta)[1]
    mean = (avg*w[:,None]).mean(0)
    basis = np.eye(len(NAMES))
    starts = [fixed,mean,basis[cfg['anchor_index']],np.ones(len(basis))/len(basis)]
    fitted = []
    for init in starts:
        best = init.copy()
        p = pool_probs(best,probs)
        err = loss(p,y,w)
        for step in [.50,.30,.15,.075,.035,.015]:
            for _ in range(6):
                trial = [(loss((1-step)*p+step*probs[:,:,i],y,w),i) for i in range(len(NAMES))]
                v,i = min(trial)
                if v>=err-1e-10:
                    break
                best = (1-step)*best+step*basis[i]
                p = pool_probs(best,probs)
                err = v
        fitted.append((err,best.tolist()))
    result = dict(mean=mean.tolist(),best=min(fitted)[1],attempts=fitted)
    print('fit constant error',min(fitted)[0],flush=True)
    (OUT/'static.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    train()
