"""Cache potential outcomes for exact replay. Selection never receives an unobserved score."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from b20_net import PERM
from b202 import trained,align
from b21_tune import heuristic,confidence
from b212 import get,within,control
from b213 import glare
from b22_scene import ROOT,SPLITS


def labels(s):
    with np.load(ROOT/f'{s}.npz') as f:
        return (f['perm'][:,None]==PERM).all(-1).argmax(-1),f['twins']


def state(net,x):
    # Exactly the B20.2 recurrence, with separate lengths at entry and exit.
    raw = x.reshape(-1,1,12,12)
    low = F.avg_pool2d(raw,3,1,1,count_include_pad=False)
    from b20_net import norm
    fields = net.encode(torch.cat([raw,norm(raw),norm(raw-low)],1))
    spec = fields[:,:1].sigmoid()*raw
    code = torch.cat([raw,spec,fields[:,1:2],norm(raw-spec),fields[:,2:]],1)
    z,mass = 0.,0.
    for obs in code.reshape(len(x)*3,-1,8,12,12).unbind(1):
        feat = obs[:,3:]
        diff = (feat-z).abs().mean(1,keepdim=True)
        w = net.write(torch.cat([obs[:,:3],diff],1)).sigmoid()
        mass = mass+w
        z = z+w/(mass+1e-5)*(feat-z)
    return z.reshape(len(x),3,5,12,12)


def paths(prefix):
    base = json.loads((ROOT.parent/'b21/config.json').read_text())
    level = json.loads((ROOT.parent/'b21/quota.json').read_text())['level']
    k = '21'
    one = torch.where(glare(prefix)>=level,get(21).choose(prefix),
                      heuristic(prefix,base[k]['expert']['action']))
    alt = heuristic(prefix,base['rule']['action'])
    return one,alt


def actions(x,first):
    # Second view changes lateral side. Maintain elevation if the first was not saturated.
    pixels = x[torch.arange(len(x)),3+first]
    high = (pixels>.94).float().mean((1,2,3,4))>.18
    return first^torch.where(high,3,1)


@torch.no_grad()
def extract(x):
    one,alt = paths(x[:,:3])
    two = actions(x,one)
    net = trained(20)
    z = []
    q = []
    cfg = json.loads((ROOT.parent/'b21/config.json').read_text())['rule']
    context = within(x[:,:3])
    idx = torch.arange(len(x))
    for sl in idx.split(40):
        v = x[sl]
        entry = torch.cat([v[:,0],v[:,1]],2)
        ref = state(net,entry)
        probe = v[:,2]
        first = x[sl,3+one[sl]]
        second = x[sl,3+two[sl]]
        options = [probe,torch.cat([probe,first],2),torch.cat([probe,first,second],2)]
        z.append(torch.stack([align(torch.stack([ref,state(net,p)],1)) for p in options],1))
        q.append(torch.stack([(p>.94).float().mean((1,2,3,4)) for p in options],1))
    pair = torch.stack([torch.cat([x[:,0],x[:,1]],2),torch.cat([x[:,2],x[idx,3+alt]],2)],1)
    traditional = control(pair,*cfg['matcher'])
    rank = confidence(traditional,cfg['rank'])+.2*context[:,0]
    return dict(scores=torch.cat(z),saturation=torch.cat(q),ctx=context,
                actions=torch.stack([one,two],1),rule=traditional,rank=rank,rule_action=alt)


def prepare(s):
    with np.load(ROOT/f'{s}.npz') as f:
        x = torch.from_numpy(f['patches']).float().mean(-1)/255
    np.savez_compressed(ROOT/f'paths{s}.npz',**{k:v.numpy() for k,v in extract(x).items()})
    print(s,flush=True)


if __name__=='__main__':
    for s,_,_ in SPLITS:
        prepare(s)
