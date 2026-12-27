"""Isolate light selection from the decision whether to acquire."""
import json
import csv
import numpy as np
import torch
from b22_eval import quota,anchors,interval,B
from b23_model import ROOT,SEEDS,DEV,TEST,data,truth,targets,estimate,restore


def auc(score,label):
    score,label = np.asarray(score),np.asarray(label,dtype=bool)
    # Average ranks handle ties exactly.
    _,idx,num = np.unique(score,return_inverse=True,return_counts=True)
    ranks = (num.cumsum()-(num-1)/2)[idx]
    n = int(label.sum())
    if n==0 or n==len(label):
        return None
    return float((ranks[label].sum()-n*(n+1)/2)/(n*(len(label)-n)))


def fixed(d,j,k):
    if not j:
        return torch.full((len(d['pre']),),k)
    return d['action'][:,0]^k


def policies(d,j,light):
    out = dict(previous=d['action'][:,j],fixed=fixed(d,j,light))
    for seed in SEEDS:
        prob,possible,gain = estimate(restore(seed),d,j)
        out['value'+str(seed)] = gain.argmax(1)
        repair = prob[:,:,1].clone()
        if j:
            repair.scatter_(1,d['action'][:,:1],-1.)
        out['repair'+str(seed)] = repair.argmax(1)
    return out


def calibrate():
    d = data(DEV)
    y,_ = truth(DEV)
    idx = torch.arange(len(y))
    configs = []
    for j in range(2):
        def correct(k):
            return int((d['out'][idx,j,fixed(d,j,k)].argmax(1)==y).sum())
        light = max(range(j,4),key=correct)
        cuts = {}
        for name,a in policies(d,j,light).items():
            cuts[name] = anchors(d['out'][idx,j,a].amax(1).numpy())
        if j==0:
            cuts['rule'] = anchors(d['rank'].numpy())
        configs.append(dict(light=light,anchors=cuts))
    (ROOT/'config.json').write_text(json.dumps(configs,indent=2)+'\n')


def diagnostics(d,y,tw,j,seed,w,start):
    code,valid,pre,recoverable = targets(d,y,tw,j)
    p,possible,g = estimate(restore(seed),d,j)
    selected = g.argmax(1)
    result = {}
    for cls,name in [(1,'repair'),(2,'damage')]:
        score,actual = p[:,:,cls][valid],code[valid]==cls
        mask = valid & (~pre if cls==1 else pre)[:,None]
        result[name] = dict(auc=auc(score,actual),conditional=auc(p[:,:,cls][mask],code[mask]==cls),
                            brier=float(((score-actual.float())**2).mean()),
                            prevalence=float(actual.float().mean()))
    result['recoverable'] = auc(possible,recoverable)
    result['recoverable_when_wrong'] = auc(possible[~pre],recoverable[~pre])
    result['oracle_correct'] = int(((code%2==1)&valid).any(1).sum())
    result['pre_correct'] = int(pre.sum())
    result['recoverable_wrong_n'] = int((recoverable&~pre).sum())
    result['wrong_n'] = int((~pre).sum())
    for i in range(len(y)):
        for k in range(4):
            if valid[i,k]:
                w.writerow([start+i,seed,j,k,int(pre[i]),int(code[i,k]),int(recoverable[i]),
                            float(p[i,k,1]),float(p[i,k,2]),float(possible[i]),int(selected[i]==k)])
    return result


def run(start):
    d = data([start])
    y,t = truth([start])
    idx = torch.arange(len(y))
    cfg = json.loads((ROOT/'config.json').read_text())
    report = []
    with (ROOT/f'{start}.csv').open('w',newline='') as f,(ROOT/f'potential{start}.csv').open('w',newline='') as h:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['seed','stage','method','action','truth','twin','before','after','confidence','accept'])
        q = csv.writer(h,lineterminator='\n')
        q.writerow(['seed','head','stage','action','before_ok','transition','recoverable','repair','damage','possible','chosen'])
        for j in range(2):
            stats,blocks = {},{}
            orig = d['pre'][:,j].argmax(1)
            plans = policies(d,j,cfg[j]['light'])
            if not j:
                plans['rule'] = d['rule_action']
            for name,a in plans.items():
                z = d['rule'] if name=='rule' else d['out'][idx,j,a]
                guess = z.argmax(1)
                conf = (d['rank'] if name=='rule' else z.amax(1)).numpy()
                release,_ = quota(conf,cfg[j]['anchors'][name])
                bad = (guess!=y).numpy()
                prev = (orig!=y).numpy()
                stats[name] = dict(correct=int((~bad).sum()),repair=int((prev&~bad).sum()),
                    damage=int((~prev&bad).sum()),released_wrong=int(bad[release].sum()),
                    selected_twins=int(t.numpy()[release].sum()),actions=np.bincount(a.numpy(),minlength=4).tolist())
                blocks[name] = np.stack([bad.reshape(-1,B).mean(1),(bad&release).reshape(-1,B).mean(1)*2],1)
                for i in range(len(y)):
                    w.writerow([start+i,j,name,int(a[i]),int(y[i]),int(t[i]),int(orig[i]),int(guess[i]),
                                float(conf[i]),int(release[i])])
            def avg(k):
                return blocks[k] if k in blocks else np.mean([blocks[k+str(i)] for i in SEEDS],0)
            contrasts = {k:[interval(v) for v in (avg(k)-avg('value')).T]
                         for k in ['previous','fixed','repair']+([] if j else ['rule'])}
            diag = {i:diagnostics(d,y,t,j,i,q,start) for i in SEEDS}
            report.append(dict(counts=stats,contrasts=contrasts,diagnostics=diag))
            print(start,j,{k:avg(k).mean(0).round(4).tolist() for k in ('previous','value','repair','fixed')},flush=True)
    (ROOT/f'{start}.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    calibrate()
    for split in TEST:
        run(split)
