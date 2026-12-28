"""Reused external archives, offline diagnostics and fixed-pair cap transfer."""
import argparse
import json
from pathlib import Path
import numpy as np

from b454_budget import (TOL,selected,classify,grid,dense_minimum,feasible_graph,shortest,
                         farthest,widest_two,causal_counts)
from b453_trios import read,PATH,ROOT as TRIOS
from b45_external import source,anonymize,ARCHIVE
from b45_grid import ROOT as B45

ROOT = B45/'budget'


def sequence(data,dataset):
    if dataset=='trios':
        with np.load(TRIOS/'design.npz') as f:
            release = f['d1']
        for k,x in enumerate(read(data,False)):
            yield x.reshape(-1,50,3,2),release[k],[45302,1,k],37,[12,25]
    else:
        with np.load(B45/'design.npz') as f:
            release = f['release_60']
        start = 0
        for k,a in enumerate(source(data),1):
            n = len(a)//60
            x = a[:n*60,:,2:5].reshape(n,60,a.shape[1],3)
            yield x,release[start:start+n],[4550,k,60],48,[15,33]
            start += n
        assert start==len(release)


def nested(gap,pair):
    ticks = [0,gap]
    for k in range(gap):
        if k in {0,1,2,4,8,16,gap-1}:
            yield k,np.array(ticks)
        if k==gap-1:
            break
        if k<2:
            new = pair[k]
        else:
            l = int(np.argmax(np.diff(ticks)))
            new = (ticks[l]+ticks[l+1])//2
        ticks = sorted([*ticks,new])


def evaluate(x,y,ref,pair):
    gap = x.shape[1]-1
    lo,hi = grid(x)
    low = dense_minimum(lo)
    assert (ref>=low-TOL).all()
    upper = widest_two(hi)
    out = dict(ref=ref,low=low)
    fixed = selected(x[:,[0,*pair,gap]],np.array([0,*pair,gap]))
    out.update(fixed_lower=fixed['lower'],fixed_upper=fixed['upper'],
               fixed_wrong=(fixed['assignment']!=y).any(1))
    for name,v in [('anonymous',low),('reference',ref)]:
        graph = feasible_graph(lo,hi,v)
        d = shortest(graph)
        check = farthest(graph)
        np.testing.assert_array_equal(d,check)
        np.testing.assert_array_equal((d>=0)&(d<=2),upper>v+TOL)
        np.testing.assert_array_equal(d>=0,np.diagonal(graph,1,axis1=1,axis2=2).all(1))
        ok = classify(fixed,v)==1
        assert ((~ok)|((d>=0)&(d<=2))).all()
        if name=='reference':
            assert not (ok&out['fixed_wrong']).any()
        out[name+'_fixed'] = ok
        out[name+'_cost'] = d
        causal = causal_counts(x,v)
        assert np.all((causal<0)|((d>=0)&(d<=causal)))
        out[name+'_causal'] = causal
    old = np.zeros(len(x),bool)
    for k,sel in nested(gap,pair):
        z = selected(x[:,sel],sel)
        unique = classify(z,ref)==1
        wrong = (z['displacement']!=y).any(1)
        assert not np.any(old&~unique)
        assert not (unique&(z['assignment']!=y).any(1)).any()
        out[f'cert_{k}'] = unique
        out[f'error_{k}'] = wrong
        old = unique
    return out


def record(a,keep,seed,gap,pair):
    anon,idx = anonymize(a,np.random.default_rng(seed))
    x = anon[keep,4:5+gap]
    start = idx[keep,4].argsort(1)
    y = np.take_along_axis(start,idx[keep,4+gap],axis=1)
    cap = np.linalg.norm(np.diff(a[keep,4:5+gap],axis=1),axis=3).max((1,2))
    size = 6 if x.shape[2]==5 else 64
    rows = [evaluate(x[i:i+size],y[i:i+size],cap[i:i+size],pair) for i in range(0,len(x),size)]
    return {k:np.concatenate([row[k] for row in rows]) for k in rows[0]}


def counts(z):
    n = len(z['ref'])
    result = dict(n=n,nested={},cap_violations=int((z['ref']>z['low']+TOL).sum()))
    for name in ('reference','anonymous'):
        val = z[name+'_cost']
        safe = z[name+'_causal']
        fixed = z[name+'_fixed']
        table = dict(fixed=int(fixed.sum()),fixed_wrong=int((fixed&z['fixed_wrong']).sum()),
                     two_retimed=int(((val>=0)&(val<=2)&~fixed).sum()),more=int((val>2).sum()),
                     impossible=int((val<0).sum()),causal_two=int(((safe>=0)&(safe<=2)).sum()),
                     causal_finite=int((safe>=0).sum()),histogram=np.bincount(val[val>=0]).tolist())
        assert table['fixed']+table['two_retimed']+table['more']+table['impossible']==n
        result[name] = table
    for k in z:
        if k.startswith('cert_'):
            key = k.split('_')[1]
            wrong = z['error_'+key]
            result['nested'][key] = dict(unique=int(z[k].sum()),disagreement=int(wrong.sum()),
                                         disagreement_despite_unique=int((wrong&z[k]).sum()))
    if 'proxy' in z:
        yes = z['proxy']==1
        violation = z['ref']>z['limit']+TOL
        assert not (yes&~violation&z['fixed_wrong']).any()
        result['proxy'] = dict(cap_exceeded=int(violation.sum()),invalid=int((z['proxy']==-1).sum()),
                   ambiguous=int((z['proxy']==0).sum()),unique=int(yes.sum()),
                   false_unique=int((yes&z['fixed_wrong']).sum()),
                   unique_and_cap_met=int((yes&~violation).sum()))
    return result


def run(file,name):
    trials = []
    for i,data in enumerate(sequence(file,name)):
        row = record(*data)
        trials.append(row)
        print(name,i+1,len(row['ref']),flush=True)
    for k,z in enumerate(trials):
        others = np.concatenate([row['low'] for i,row in enumerate(trials) if i!=k])
        cap = np.quantile(others,.95,method='higher')
        z['limit'] = np.full_like(z['ref'],cap)
        z['proxy'] = classify(dict(lower=z['fixed_lower'],upper=z['fixed_upper']),cap)
    aggregate = counts({k:np.concatenate([row[k] for row in trials]) for k in trials[0]})
    aggregate['trials'] = [counts(z) for z in trials]
    if name=='trios':
        assert aggregate['n']==11664 and aggregate['nested']['2']['disagreement']==6926
        assert aggregate['nested']['0']['disagreement']==7486
    else:
        assert aggregate['n']==161 and aggregate['reference']['fixed']==28
        assert aggregate['nested']['2']['disagreement']==19
    return aggregate


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--trios',type=Path,default=PATH)
    p.add_argument('--zef',type=Path,default=ARCHIVE)
    args = p.parse_args()
    results = {name:run(getattr(args,name),name) for name in ('trios','zef')}
    (ROOT/'results.json').write_text(json.dumps(results,indent=1)+'\n',encoding='utf8')
