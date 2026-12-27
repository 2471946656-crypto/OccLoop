"""Frozen transfer with unseen grain direction. Offline rank coverage uses no labels."""
import csv
import json
import numpy as np
import torch
from b203 import ROOT,SEEDS,control,forward,trained,margin,load
from b20_eval import ci


def policy():
    x,_,_ = load(218000)
    cfg = json.loads((ROOT/'follow.json').read_text())
    return {k:float(margin(v).median()) for k,v in methods(x,cfg).items()}


@torch.no_grad()
def methods(x,cfg):
    out = {'strong':control(x,*cfg['grid'][0][1:])}
    for i in SEEDS:
        out[f'paired{i}'] = forward(trained(i),x)[0]
    return out


def run(s,threshold):
    cfg = json.loads((ROOT/'follow.json').read_text())
    x,y,_ = load(s)
    metrics = {}
    passes = {}
    with (ROOT/f'check{s}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['seed','method','truth','guess','margin','correct','accept','top_half','scores'])
        for k,z in methods(x,cfg).items():
            m = margin(z)
            guess = z.argmax(1)
            ok = guess==y
            release = m>threshold[k]
            half = torch.zeros_like(ok)
            half[m.argsort(descending=True,stable=True)[:len(ok)//2]] = True
            for i in range(len(y)):
                w.writerow([s+i,k,int(y[i]),int(guess[i]),float(m[i]),int(ok[i]),
                            int(release[i]),int(half[i]),z[i].tolist()])
            passes[k] = ok.numpy().astype(float)
            metrics[k] = dict(correct=int(ok.sum()),accepted=int(release.sum()),wrong=int((release&~ok).sum()),
                              top_half_wrong=int((half&~ok).sum()))
    diff = np.mean([passes[f'paired{i}'] for i in SEEDS],0)-passes['strong']
    data = dict(n=len(y),methods=metrics,paired=ci(diff))
    print(s,data,flush=True)
    (ROOT/f'check{s}.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    threshold = policy()
    (ROOT/'policy.json').write_text(json.dumps(threshold,indent=2)+'\n')
    for s in [221000,222000]:
        run(s,threshold)
