"""Post-test objective controls. No fresh trial, original weights and test data are untouched."""
import hashlib
import json
import numpy as np
import torch
from torch.nn import functional as F
from b446_dev import load, OUT
from b446_model import (Contrast,inputs,normalize,pairs,criterion,RUNS,compare_inputs,symmetric,decide)

FOLDER = OUT/'contrast'
MODELS = ('axis','again','third')
KINDS = ('one','square','scalar')
METHODS = ('original','forward',*KINDS)


def original(name):
    return json.loads((OUT/(name+'.json')).read_text(encoding='utf-8'))


def construct(kind,d):
    return Contrast(d,'direct' if kind=='scalar' else 'axis')


def start(kind,seed,d):
    torch.manual_seed(seed)
    # Align the minibatch draws with the original three-output head even for scalar.
    reference = construct('original',d)
    state = torch.get_rng_state()
    if kind=='scalar':
        torch.manual_seed(seed)
        net = construct(kind,d)
        for x,y in zip(list(net.parameters())[:4],list(reference.parameters())[:4]):
            assert torch.equal(x,y)
        torch.set_rng_state(state)
        return net
    return reference


def targets(dataset,kind):
    if kind!='one':
        return dataset
    return tuple(torch.cat([v[:len(v)//2]]*2) for v in dataset)


def loss(output,y,kind):
    if kind=='one':
        return F.cross_entropy(output,y,reduction='none')
    if kind=='square':
        p = output.softmax(1)
        score = p[:,2]-p[:,0]
    elif kind=='scalar':
        score = output[:,0]
    else:
        raise ValueError(kind)
    return (score-(y.float()-1))**2


@torch.no_grad()
def gains(features,meta,model,kind):
    h,offers,anchor,k = features
    a,b = compare_inputs(normalize(h,meta),anchor,k)
    def run(v):
        return model(torch.from_numpy(v))
    if kind=='scalar':
        return ((run(a)-run(b))[:,:,0]*.5).numpy()
    p = run(a).softmax(2).numpy()
    if kind not in ('forward','one'):
        p = symmetric(p,run(b).softmax(2).numpy())
    return p[:,:,2]-p[:,:,0]


def fit_one(kind,name,train,v,val):
    meta = original(name)
    x,y,w = targets(train,kind)
    assert len(x)==meta['examples'] and x.shape[1]==119
    seed = RUNS[name]
    model = start(kind,seed,x.shape[1])
    opt = torch.optim.AdamW(model.parameters(),lr=.0035,weight_decay=.035)
    best,record = None,[]
    digest = hashlib.sha256()
    for epoch in range(1,33):
        model.train()
        order = torch.randperm(len(x))
        digest.update(order.numpy().astype('<i8').tobytes())
        for j in order.split(512):
            values = loss(model(x[j]),y[j],kind)
            opt.zero_grad(set_to_none=True)
            (w[j]*values).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
        if epoch%4:
            continue
        pred = decide(gains(v,meta,model.eval(),kind),v[1],v[2])
        row = [*criterion(pred,val,v[2]),epoch]
        if best is None or row<best:
            best = row
            params = {k:t.detach().clone() for k,t in model.state_dict().items()}
        record.append(row)
    key = kind+'_'+name
    torch.save(params,FOLDER/(key+'.pt'))
    stats = dict(seed=seed,kind=kind,scales_from=name,epochs=record,selected=best,
                 parameters=sum(p.numel() for p in model.parameters()),
                 examples=len(x),order_sha256=digest.hexdigest())
    print(key,best,flush=True)
    return stats


def main():
    torch.set_num_threads(2)
    FOLDER.mkdir(exist_ok=True)
    fit,val = load('fit'),load('val')
    with np.load(OUT/'splits.npz') as splits:
        for k,block in [('fit',fit),('val',val)]:
            np.testing.assert_array_equal(splits[k],block['seed'])
    meta = original('axis')
    for k in ('mean','sd','k','examples'):
        assert all(original(key)[k]==meta[k] for key in MODELS)
    train = pairs(inputs(fit,'axis'),fit,meta)
    v = inputs(val,'axis')
    records = {}
    for name in MODELS:
        data = {kind:fit_one(kind,name,train,v,val) for kind in KINDS}
        assert len({a['order_sha256'] for a in data.values()})==1
        records[name] = data
    (FOLDER/'fit.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
