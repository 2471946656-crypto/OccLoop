"""Freeze the original GRU. Audit first irreversible releases, including wrong ones."""
import json
import csv
import numpy as np
import torch
from b31_model import features,predict
from b32_bank import ROOT,DEV,TEST
from b32_reach import STATIC,read,schedule,filter_paths

NAMES = [*STATIC,'active']
FIELDS = ('release','correct','wrong','truth_excluded','empty','survivors','singleton','final_accuracy')


def decisions(p,allowed,method):
    size = allowed.sum(-1)
    filtered = p*allowed
    guess = filtered.argmax(-1)
    if method=='b31':
        guess = p.argmax(-1)
        release = p.max(-1)>=.90
    elif method=='singleton':
        release = size==1
    elif method=='renorm':
        release = filtered.max(-1)>=.90*filtered.sum(-1)
    else:
        assert method=='joint'
        release = (size==1)&(filtered.max(-1)>=1/6)
    release &= size>0
    return guess,release


def outcomes(p,f,y,k):
    guess,release = decisions(p,f,k)
    i = np.arange(len(y))
    emit = release.any(1)
    first = release.argmax(1)
    chosen = np.where(emit,guess[i,first],-1)
    hit = chosen==y
    truth = f[i,:,y]
    size = f.sum(-1)
    fields = np.column_stack([emit,hit,emit&~hit,(~truth).any(1),(size==0).any(1),
                              size[:,-1],size[:,-1]==1,(size[:,-1]>0)&(guess[:,-1]==y)])
    return fields,chosen,np.where(emit,18+first,-1)


def summarize(v):
    d = dict(zip(FIELDS,v.mean(0).tolist()))
    d['release_error'] = d['wrong']/d['release'] if d['release'] else None
    return d


def ci(v):
    draw = np.random.default_rng(32).choice(v,(10000,len(v))).mean(1)
    return [float(v.mean()),*np.percentile(draw,[1.25,98.75]).tolist()]


def run(s):
    obs,x = read(s)
    p = predict(features(torch.from_numpy(obs),'joint'),'joint',31)
    with np.load(ROOT/f'tracks{s}.npz') as d:
        seed,y,twin,kind = [d[k] for k in ('seed','label','twin','kind')]
    groups = dict(ordinary_twin=(kind==0)&twin,ordinary_distinct=(kind==0)&~twin,
                  matched_twin=kind==1,matched_distinct=kind==2)
    counts = {}
    arrays = dict(p=p)
    with (ROOT/f'{s}.csv').open('w',newline='') as file:
        w = csv.writer(file,lineterminator='\n')
        w.writerow('family kind twin truth plan ticks mask0 mask1 mask2 mask3 mask4 label frame'.split())
        for name in NAMES:
            plan = schedule(x,name)
            f = filter_paths(obs,x,plan)
            arrays[name] = f
            arrays[name+'_ticks'] = plan
            counts[name] = {}
            for k in ('b31','singleton','renorm','joint'):
                v,chosen,t = outcomes(p,f,y,k)
                counts[name][k] = v
            w.writerows(zip(seed,kind,twin.astype(int),y,[name]*len(y),((2**plan).sum(1)).astype(int),
                            *(f@(2**np.arange(6))).T,chosen,t))
    np.savez_compressed(ROOT/f'paths{s}.npz',**arrays)
    report = {}
    for key,mask in groups.items():
        g = {k:{j:summarize(v[mask]) for j,v in methods.items()} for k,methods in counts.items()}
        def compare(a,b):
            diff = a[mask,1]-b[mask,1]
            return ci(diff.reshape(-1,6).mean(1) if key.startswith('matched') else diff)
        base = counts['none']['b31']
        g['active_minus_b31'] = compare(counts['active']['joint'],base)
        g['active_minus_five'] = compare(counts['active']['joint'],counts['five']['joint'])
        g['nine_minus_b31'] = compare(counts['nine']['joint'],base)
        g['minimum'] = {}
        for method in ('joint','singleton'):
            g['minimum'][method] = next((len(ticks) for k,ticks in STATIC.items()
                                         if g[k][method]['release']>=.90 and g[k][method]['wrong']==0
                                         and g[k][method]['truth_excluded']==0),None)
        a = g['active']['joint']
        g['passed'] = bool(g['active_minus_b31'][1]>0 and a['wrong']<=g['none']['b31']['wrong']
                           and a['truth_excluded']==0)
        report[key] = g
    (ROOT/f'{s}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(s,report['ordinary_twin']['active_minus_b31'],flush=True)


if __name__=='__main__':
    for s in TEST:
        run(s)
