"""Causal value banking on a fixed B22 first-light prefix."""
import json
import csv
import torch
import numpy as np
from b23_bank import ROOT,FOLLOW
from b23_model import data,truth,estimate,restore,DEV,SEEDS
from b22_eval import anchors,quota,B,interval
from b222 import banked


def budget(save,spend):
    count = np.ones(len(save),int)
    forced = np.zeros(len(save),bool)
    for i in range(len(count)):
        if i%B==0:
            credit = 0
        left = B-1-i%B
        if credit<min(2,left) and save[i]:
            count[i] = 0
            credit += 1
        elif credit and (credit>left or spend[i]):
            count[i] = 2
            forced[i] = credit>left
            credit -= 1
        if left==0:
            assert credit==0
    return count,forced


def replay(d):
    # Only stage 0 is available before the first acquisition; stage 1
    # is used only if that first acquisition occurred.
    pre = d['pre'].numpy()
    out = d['out'].numpy()
    n = len(pre)
    ix = np.arange(n)
    original = d['action'].numpy()
    base = pre[:,1]
    choices = {}
    def add(k,count,light,forced,veto):
        z = base.copy()
        zero,two = count==0,(count==2)&~veto
        z[zero] = pre[zero,0]
        z[two] = out[ix[two],1,light[two]]
        choices[k] = (z,count,light,forced,veto)
    empty = np.zeros(n,bool)
    add('uniform',np.ones(n,int),original[:,1],empty,empty)
    prev,mandatory = banked(pre.max(2),[.98,.45,.95,2])
    add('credit',prev,original[:,1],mandatory.astype(bool),empty)
    for seed in SEEDS:
        model = restore(seed)
        _,u,g = estimate(model,d,0)
        _,v,h = estimate(model,d,1)
        first = g.numpy()[ix,original[:,0]]
        second = h.amax(1).numpy()
        light = h.argmax(1).numpy()
        save = (first<=.02)&((pre[:,0].max(1)>=.90)|(u.numpy()<.10))
        spend = (second>=.05)&(v.numpy()>.25)
        cnt,must = budget(save,spend)
        veto = (cnt==2)&(second<=0)
        add('value'+str(seed),cnt,light,must,veto)
        add('write'+str(seed),cnt,light,must,empty)
        add('oldlight'+str(seed),cnt,original[:,1],must,empty)
        add('reroute'+str(seed),prev,light,mandatory.astype(bool),empty)
    return choices


def tune():
    records = replay(data(DEV))
    cfg = {k:anchors(v[0].max(1)) for k,v in records.items()}
    (ROOT/'bankconfig.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print({k:np.bincount(v[1],minlength=3).tolist() for k,v in records.items() if k in ['credit','value23']},flush=True)


def run(s):
    d = data([s])
    y,twin = [v.numpy() for v in truth([s])]
    cfg = json.loads((ROOT/'bankconfig.json').read_text())
    stats,blocks = {},{}
    with (ROOT/f'bank{s}.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['seed','method','extra','first','second','forced_extra','retain','truth','twin','guess',
                    'confidence','release','forced_release','uniform_guess'])
        for name,(z,count,light,must,veto) in replay(d).items():
            guess,c = z.argmax(1),z.max(1)
            ok = guess==y
            ref = d['pre'][:,1].argmax(1).numpy()
            accept,forced = quota(c,cfg[name])
            before = ref==y
            stats[name] = dict(counts=np.bincount(count,minlength=3).tolist(),forced_extra=int(must.sum()),
                retained=int(veto.sum()),wrong=int((~ok).sum()),released_wrong=int((accept&~ok).sum()),
                twins_released=int(twin[accept].sum()),repairs=int((~before&ok).sum()),damage=int((before&~ok).sum()),
                save_net=int(((count==0)&ok).sum()-((count==0)&before).sum()),
                second_net=int(((count==2)&ok).sum()-((count==2)&before).sum()))
            blocks[name] = np.stack([(~ok).reshape(-1,B).mean(1),(accept&~ok).reshape(-1,B).mean(1)*2],1)
            for i in range(len(y)):
                w.writerow([s+i,name,count[i],int(d['action'][i,0]) if count[i] else -1,
                            light[i] if count[i]==2 else -1,int(must[i]),int(veto[i]),y[i],int(twin[i]),
                            guess[i],float(c[i]),int(accept[i]),int(forced[i]),ref[i]])
    methods = ['value','uniform','credit','write','oldlight','reroute']
    def keys(k):
        return [k] if k in stats else [k+str(i) for i in SEEDS]
    def avg(k):
        return np.mean([blocks[m] for m in keys(k)],0)
    summary = {k:{field:np.mean([stats[m][field] for m in keys(k)],axis=0).tolist()
                  for field in stats[keys(k)[0]]} for k in methods}
    diff = {k:[interval(a) for a in (avg(k)-avg('value')).T] for k in methods[1:]}
    report = dict(counts=stats,summary=summary,contrasts=diff)
    (ROOT/f'bank{s}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(s,{k:r['released_wrong'] for k,r in summary.items()},flush=True)


if __name__=='__main__':
    tune()
    for s in FOLLOW:
        run(s)
