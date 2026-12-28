"""Can the system improve on an anisotropic DP without knowing the motion generator?"""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from b446_features import prepare,rows,trace,compare_inputs,symmetric,decide
from b446_dev import OUT,load

RUNS = dict(axis=446,again=1446,third=2446,current=446,votes_only=446,
            no_axis=446,direct=446,linear=446)
CFG = json.loads((OUT/'candidates.json').read_text())


class Contrast(nn.Module):
    def __init__(self,d,kind):
        super().__init__()
        outputs = 1 if kind=='direct' else 3
        self.body = nn.Linear(d,outputs) if kind=='linear' else nn.Sequential(
            nn.Linear(d,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,outputs))

    def forward(self,x):
        return self.body(x)


def inputs(data,kind,reset=False):
    count = 16 if kind=='no_axis' else 17
    x,available,anchor = prepare(data['z'][...,:count],CFG['T'][:count])
    current = data['mom']
    past = trace(current,data['valid'])
    h = rows(x,current,np.zeros_like(past) if reset else past,kind)
    return h.reshape(-1,6,h.shape[-1]),available.reshape(-1,6),anchor.ravel(),x.shape[-1]


def normalize(x,meta):
    mu = np.array(meta['mean'],dtype='f')
    sigma = np.array(meta['sd'],dtype='f')
    return ((x-mu)/sigma).clip(-5,5)


@torch.no_grad()
def predict(features,meta,net):
    h,offers,anchor,k = features
    x = normalize(h,meta)
    if meta['name']=='direct':
        p = net(torch.from_numpy(x)).numpy()[...,0]
        return np.where(offers,p,-np.inf).argmax(1),None
    left,right = compare_inputs(x,anchor,k)
    def run(t):
        return net(torch.from_numpy(t)).softmax(2).numpy()
    p = symmetric(run(left),run(right))
    return decide(p[:,:,2]-p[:,:,0],offers,anchor),p


def weights(data):
    g = data['group']
    freq = np.bincount(g)
    return (np.broadcast_to((len(g)/len(freq)/freq[g])[:,None],data['y'].shape)
            *data['valid']).ravel().astype('f')


def pairs(inputs_,data,meta):
    h,offers,anchor,k = inputs_
    x = normalize(h,meta)
    good = weights(data)
    truth = data['y'].ravel()
    valid = (np.arange(6)!=anchor[:,None])&offers&(good[:,None]>0)
    i,j = np.where(valid)
    # Alternative correct, neither correct, or DP correct, with equal per-job weight.
    event = (truth[i]==j).astype(int)+1-(truth[i]==anchor[i])
    w = good[i]/valid.sum(1)[i]
    a,b = x[i,j,:k],x[i,anchor[i],:k]
    ctx = x[i,j,k:]
    z = np.concatenate([np.column_stack([a,b,ctx]),np.column_stack([b,a,ctx])])
    w = np.r_[w,w].astype('f')
    return tuple(map(torch.from_numpy,(z,np.r_[event,2-event],w/w.mean())))


def training_examples(inputs_,data,meta):
    if meta['name']=='direct':
        x = normalize(inputs_[0],meta)
        return tuple(map(torch.from_numpy,(x,data['y'].ravel().astype('int64'),weights(data))))
    return pairs(inputs_,data,meta)


def criterion(pred,data,initial):
    y = data['y']
    wrong = (pred.reshape(y.shape)!=y)|~data['valid']
    rate = np.array([wrong[data['group']==i].mean() for i in range(20)])
    hurt = ((initial.reshape(y.shape)==y)&wrong).sum()
    return [float(rate.mean()),int(wrong.sum()),int(hurt)]


def train(name,fit,val):
    torch.manual_seed(RUNS[name])
    in_fit = inputs(fit,name)
    h,_,_,k = in_fit
    flat = h.reshape(-1,h.shape[-1])
    meta = dict(seed=RUNS[name],name=name,mean=flat.mean(0,dtype='d').tolist(),
                sd=flat.std(0,dtype='d').clip(min=1.e-7).tolist(),k=k)
    x,target,w = training_examples(in_fit,fit,meta)
    del h,in_fit,flat
    v = inputs(val,name)
    d = x.shape[-1]
    model = Contrast(d,name)
    opt = torch.optim.AdamW(model.parameters(),lr=.0035,weight_decay=.035)
    best,record = None,[]
    for epoch in range(1,33):
        model.train()
        for j in torch.randperm(len(x)).split(512):
            z = model(x[j])
            loss = F.cross_entropy(z.squeeze(-1),target[j],reduction='none')
            opt.zero_grad(set_to_none=True)
            (w[j]*loss).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
        if epoch%4:
            continue
        pred,_ = predict(v,meta,model.eval())
        result = [*criterion(pred,val,v[2]),epoch]
        if best is None or result<best:
            params = {k:t.detach().clone() for k,t in model.state_dict().items()}
            best = result
        record.append(result)
    meta.update(d=d,epochs=record,selected=best,parameters=sum(p.numel() for p in model.parameters()),
                examples=len(x))
    torch.save(params,OUT/(name+'.pt'))
    (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
    print(name,meta['parameters'],meta['examples'],best,flush=True)


def restore(name):
    meta = json.loads((OUT/(name+'.json')).read_text())
    net = Contrast(meta['d'],name)
    net.load_state_dict(torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=True))
    return meta,net.eval()


if __name__=='__main__':
    torch.set_num_threads(2)
    fit,val = load('fit'),load('val')
    for name in RUNS:
        train(name,fit,val)
