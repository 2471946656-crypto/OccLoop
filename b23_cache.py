"""Replay all possible next actions for supervised learning and retrospective scoring."""
import numpy as np
import torch
from b20_net import PERM
from b22_model import paths
from b23_bank import ROOT,TRAIN,DEV,TEST,FOLLOW,extract,state,align,trained,posterior,cues


def source(s):
    return (ROOT if s>=250000 else ROOT.parent/'b22')/f'{s}.npz'


def labels(s):
    with np.load(source(s)) as f:
        return (f['perm'][:,None]==PERM).all(-1).argmax(-1),f['twins']


@torch.no_grad()
def counter(x,base):
    # Branch 0: choose any of four. Branch 1: after B22's first, choose a different light.
    n = len(x)
    idx = torch.arange(n)
    first = base['actions'][:,0]
    net = trained(20)
    initial = torch.from_numpy(posterior(base,22))
    outputs = []
    for sl in idx.split(48):
        v = x[sl]
        ref = state(net,torch.cat([v[:,0],v[:,1]],2))
        first_obs = x[sl,3+first[sl]]
        batch = []
        for a in range(4):
            extra = v[:,3+a]
            for j in (0,1):
                p = torch.cat([v[:,2],extra],2) if j==0 else torch.cat([v[:,2],first_obs,extra],2)
                score = align(torch.stack([ref,state(net,p)],1))
                sat = (p>.94).float().mean((1,2,3,4))
                data = {k:base[k][sl].clone() for k in ('scores','saturation','ctx')}
                data['scores'][:,j+1] = score
                data['saturation'][:,j+1] = sat
                batch.append(torch.from_numpy(posterior(data,22))[:,j+1])
        outputs.append(torch.stack(batch,1).view(len(sl),4,2,6).transpose(1,2))
    outcomes = torch.cat(outputs)
    torch.testing.assert_close(outcomes[idx,0,first],initial[:,1],atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(outcomes[idx,1,base['actions'][:,1]],initial[:,2],atol=1e-5,rtol=1e-5)
    outcomes[idx,1,first] = 0
    prefix = x[:,:3]
    next_cues = cues(torch.cat([prefix[:,:2],x[idx,3+first,None]],1))
    return dict(pre=initial[:,:2],out=outcomes,ctx=base['ctx'],action=base['actions'],
                prefix=cues(prefix),extra=next_cues,rule=base['rule'],rank=base['rank'],
                rule_action=base['rule_action'])


def prepare(s):
    with np.load(source(s)) as f:
        x = torch.from_numpy(f['patches']).float().mean(-1)/255
    data = counter(x,paths(s) if s<250000 else extract(x))
    np.savez_compressed(ROOT/f'cache{s}.npz',**{k:v.numpy() for k,v in data.items()})
    print(s,flush=True)


if __name__=='__main__':
    for s in TRAIN+DEV+TEST+FOLLOW:
        prepare(s)
