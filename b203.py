"""Evaluate material separation and identity separately on subtle texture."""
import json
import numpy as np
import torch
from b20_net import ROOT,SEEDS,load,norm
from b20_eval import classical,compose,report,infer,restore
from b202 import trained,reference,align


def control(x,method,style,r):
    if style.startswith('sym'):
        img = compose(x,method).unsqueeze(3)
        if style=='symhigh':
            img = img-torch.nn.functional.avg_pool2d(img.reshape(-1,1,12,12),3,1,1,
                                                     count_include_pad=False).reshape_as(img)
        return align(img,r)
    return classical(x,method,style,r)


def forward(net,x,flat=False):
    return [torch.cat(z) for z in zip(*(net(part,flat=flat) for part in x.split(40)))]


def margin(s):
    return -s.topk(2).values.diff(dim=1).flatten()


@torch.no_grad()
def tune():
    x,y,_ = load(218000)
    rows = []
    for m in ['average','min','weighted','trim','best']:
        for f in ['base','smooth','high','census','sym','symhigh']:
            for r in ([1,2] if f.startswith('sym') else [0,1,2]):
                z = control(x,m,f,r)
                rows.append([int((z.argmax(1)==y).sum()),m,f,r])
    rows.sort(reverse=True)
    scores = {'strong':control(x,*rows[0][1:])}
    for i in SEEDS:
        scores['paired'+str(i)] = forward(trained(i),x)[0]
    cfg = dict(grid=rows,margin={k:float(torch.quantile(margin(z),.2)) for k,z in scores.items()})
    (ROOT/'follow.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(rows[:3],cfg['margin'],flush=True)


@torch.no_grad()
def run(tag):
    x,y,_ = load(tag)
    cfg = json.loads((ROOT/'follow.json').read_text())
    pred = {'strong':control(x,*cfg['grid'][0][1:])}
    metrics = {}
    if tag>=217000:
        target = reference(tag)
        metrics['input_mae'] = float((x-target).abs().mean())
        metrics['reference_control'] = int((control(target,*cfg['grid'][0][1:]).argmax(1)==y).sum())
    for seed in SEEDS:
        key = str(seed)
        net = trained(seed)
        z,rec = forward(net,x)
        pred['paired'+key] = z
        pred['noaux'+key],rec0 = forward(trained(seed,'noaux'),x)
        pred['flat'+key] = forward(net,x,True)[0]
        pred['mono'+key] = forward(net,x[:,:,:,1::2])[0]
        pred['first'+key] = infer(restore(seed),x)[0]
        pred['oneflash'+key] = forward(net,x[:,:,:,:2])[0]
        if tag>=217000:
            metrics[key] = dict(paired_mae=float((rec-target).abs().mean()),
                                noaux_mae=float((rec0-target).abs().mean()),
                                reference_correct=int((forward(net,target)[0].argmax(1)==y).sum()))
    for k,cut in cfg['margin'].items():
        accept = margin(pred[k])>=cut
        metrics[k] = dict(accepted=int(accept.sum()),wrong=int((accept&(pred[k].argmax(1)!=y)).sum()))
    return report(tag,pred,y,metrics,'paired','follow')


if __name__=='__main__':
    tune()
    for s in (214000,215000,219000,220000):
        run(s)
