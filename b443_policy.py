"""Single-window policy, test-time inputs contain no metadata."""
import json
import numpy as np
import torch

from b44_evidence import evidence
from b44_model import values, posterior
from b44_policy import Policy, score_rows
from b442_cal import restore, columns, mix
from b442_dev import OUT as PREVIOUS
from b442_path import infer
from b443_model import restore as load, RUNS, apply, LABELS, OUT
from b443_physics import measured, PHYSICAL


def decide(z,prior,r,cap):
    i = np.arange(len(z))
    initial = prior.argmax(1)
    final = z.argmax(1)
    # Plausible alternatives must be within reach AND preferred by the new evidence alone.
    offers = (prior>=-2*cap)&(r>r[i,initial,None])
    offers[i,initial] = False
    proposed = np.where(offers,z,-np.inf).argmax(1)
    proposed = np.where(offers.any(1),proposed,initial)
    changed = initial!=final
    assert np.all(proposed[changed]==final[changed])
    return initial,final,proposed


def correction(table,models,cal):
    out = {}
    aux = {}
    for name,(cfg,net) in models.items():
        z,p,r = apply(net,cfg,table)
        out['linear_head' if name=='linear' else name] = z.argmax(1)
        if name!='capped':
            continue
        a,b,c = decide(z,p,r,cfg['cap'])
        out.update(initial=a,proposed=c,uncap_fixed=(p+r).argmax(1))
        prob = posterior(z,cal['final'])
        prev = posterior(p,cal['initial'])
        i = np.arange(len(c))
        aux.update(prior=p,delta=r,prob=prob,initial_prob=prev.max(1),
                   gain=prob[i,b]-prob[i,a],margin=-np.sort(p,axis=1)[:,-2])
    return out,aux


class Checker:
    def __init__(self):
        self.models = {name:load(name) for name in RUNS}
        self.cal = json.loads((OUT/'cal.json').read_text())

    def solve(self,table):
        return correction(table,self.models,self.cal)


class Trial:
    def __init__(self):
        self.old = Policy()
        self.rank,self.meta = restore('rank')
        self.joint,_ = restore('joint')
        self.cfg = json.loads((PREVIOUS/'calibration.json').read_text())
        self.checker = Checker()

    @torch.no_grad()
    def __call__(self,c):
        ev = evidence(c)
        valid = ev['valid']
        table = measured(c,ev['score'])
        base,_ = score_rows(ev,self.old.config,self.old.nets)
        rank = values(ev['score'],self.rank,self.meta)
        cols = columns(infer(self.joint,c),rank,ev['score'])
        old = mix(cols,self.cfg['joint']['w']).argmax(1)
        other = {k:base[k] for k in ('geogrid','anisodp','vote','borda','b432','b44')}
        new,aux = self.checker.solve(table)
        all_methods = dict(zip(LABELS,table.argmin(1).T))
        assert not (set(all_methods) & (set(other) | set(new) | {'b442'}))
        assert not (set(other) & (set(new) | {'b442'})) and 'b442' not in new
        all_methods.update(other,**new,b442=old)
        np.testing.assert_array_equal(all_methods['initial'],all_methods[self.checker.models['capped'][0]['anchor']])
        i = np.arange(len(valid))
        geom = table.argmin(1)
        dp = np.isin(np.arange(len(LABELS)),[LABELS.index(k) for k in ['dp','fitted']])
        selected = new['capped'][:,None]
        aux.update(ok=valid,selected_by_dp=(geom[:,dp]==selected).any(1),
                   dp_only=~(geom[:,~dp]==selected).any(1)&(geom[:,dp]==selected).any(1),
                   no_vote=~(geom==selected).any(1))
        return {k:np.where(valid,v,-1).astype('i1') for k,v in all_methods.items()},aux
