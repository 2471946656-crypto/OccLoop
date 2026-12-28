"""Fixed fitting schedule. Training labels give the exit permutation only."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import torch
import numpy as np
from torch.nn import functional as F
from b442_dev import OUT, FIT, VAL, read
from b442_path import Paths, encode
from b44_model import fit as fit_rank, controls, errors

# The first seed is the primary estimate. Never select a seed by held-out performance.
RUNS = dict(joint=442,joint2=1442,joint3=2442,shared=442,separate=442,single=442,plain=442,rank=44)


def tensors(row,kind):
    x,p = encode(row['c'],kind)
    return x,p,torch.as_tensor(row['y'],dtype=torch.long)


def fit_paths(train,val,kind,seed):
    torch.manual_seed(seed)
    net = Paths(kind)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.012)
    x,p,y = tensors(train,kind)
    a,b,t = tensors(val,kind)
    valid = torch.tensor(val['valid'])
    runs = torch.arange(len(y)//4)
    ok = torch.tensor(train['valid'])
    best = None
    history = []
    for epoch in range(1,41):
        net.train()
        # Uniform exposure to each scene, rotate among the four images across epochs.
        select = 4*runs+((epoch-1+runs)%4)
        select = select[ok[select]]
        for i in select[torch.randperm(len(select))].split(256):
            loss = F.cross_entropy(net(x[i],p[i]),y[i])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            optimizer.step()
        if epoch%4:
            continue
        net.eval()
        with torch.no_grad():
            z = torch.cat([net(a[i:i+384],b[i:i+384]) for i in range(0,len(t),384)])
            loss = F.cross_entropy(z[valid],t[valid])
            row = [float(loss),*errors(z.argmax(1).numpy(),val['y'],val['valid']),epoch]
            history.append(row)
            if best is None or row<best:
                best = row
                state = {k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(state)
    return net,dict(kind=kind,seed=seed,selected=best,history=history,
                    parameters=sum(p.numel() for p in net.parameters()))


def run(name):
    torch.set_num_threads(2)
    train,val = read(FIT),read(VAL)
    if name=='rank':
        net,meta = fit_rank(train,val,'full',seed=RUNS[name])
        meta.update(controls=controls(train))
    else:
        kind = 'joint' if name.startswith('joint') else name
        net,meta = fit_paths(train,val,kind,RUNS[name])
    torch.save(net.state_dict(),OUT/(name+'.pt'))
    (OUT/(name+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
    print(name,meta['selected'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('names',nargs='*')
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run,args.names or RUNS))
