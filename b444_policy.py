"""Blind single-window predictions, all controls at the identical pixel budget."""
import json
import numpy as np
import torch
from b443_policy import Trial as Older
from b443 import TRAD as PRIOR
from b444_mix import (restore,predict,combine,baselines,representation,logprob,
                       RUNS,OUT,NAMES,BANK,PAIR,DP)
from b444_physics import measured

SINGLE = tuple(BANK)
HARD = tuple(k+'_best' for k in BANK)
POOLS = ('uniform','density','scaled_density','prior_pool')
FIXED = ('fixed','static_best','mean_gate')
HISTORY = ('b432','b44','b442','b443','b443_unbounded')
TRAD = (*PRIOR,*SINGLE,*HARD,*POOLS)
MAIN = (*TRAD,*FIXED,*HISTORY)
ABLATE = ('no_dp','no_lane','no_evidence','linear_gate')


class Mixer:
    def __init__(self):
        self.base = json.loads((OUT/'controls.json').read_text())
        self.cal = json.loads((OUT/'calibration.json').read_text())
        self.constant = json.loads((OUT/'static.json').read_text())
        self.nets = {k:restore(k) for k in RUNS}

    def solve(self,row):
        out = dict(zip(NAMES,row['logit'].argmax(1).T))
        out.update(zip(HARD,row['hard'].argmax(1).T))
        controls = baselines(row,self.base)
        _,_,lp = representation(row['logit'],self.base)
        for key,name in [('static_best','best'),('mean_gate','mean')]:
            logw = np.log(np.array(self.constant[name]).clip(1.e-55))
            controls[key] = combine(np.broadcast_to(logw,(len(lp),len(logw))),lp)
        out.update({k:z.argmax(1) for k,z in controls.items()})
        votes = row['logit'].argmax(1)
        initial = out['initial']
        assert np.array_equal(initial,votes[:,self.base['anchor_index']])
        same = (votes==initial[:,None]).all(1)
        prev = np.exp(logprob(controls['initial']/self.cal['initial']))
        aux = dict(initial_prob=prev.max(1),unanimous=same,ok=row['ok'])
        for name,(net,meta) in self.nets.items():
            logp,w = predict(row,net,meta)
            out[name] = logp.argmax(1)
            if name=='gate':
                final = out[name]
                assert (final[same]==initial[same]).all()
                prob = np.exp(logprob(logp/self.cal['final']))
                i = np.arange(len(final))
                # The highest scoring alternative among all six, evaluated only under disagreement.
                rival = np.where(np.eye(6,dtype=bool)[initial],-np.inf,logp).argmax(1)
                proposal = np.where(same,initial,rival)
                assert ((initial==final)|(final==proposal)).all()
                out['proposal'] = proposal
                aux.update(prob=prob,gate_weight=w,unscaled=logp,gain=prob[i,final]-prob[i,initial],
                           no_vote=~(votes==final[:,None]).any(1))
        return out,aux

    def __call__(self,c):
        row = measured(c)
        out,aux = self.solve(row)
        return {k:np.where(aux['ok'],v,-1).astype('i1') for k,v in out.items()},aux


class Trial:
    def __init__(self):
        self.older = Older()
        self.mixer = Mixer()

    @torch.no_grad()
    def __call__(self,c):
        old,meta = self.older(c)
        out,aux = self.mixer(c)
        np.testing.assert_array_equal(meta['ok'],aux['ok'])
        keep = {k:old[k] for k in (*PRIOR,'b432','b44','b442')}
        keep.update(b443=old['capped'],b443_unbounded=old['unbounded'])
        shared = set(keep)&set(out)
        assert shared=={'dp','fitted','hard_template','soft_template','mixed_template','nominal'}
        for k in shared:
            np.testing.assert_array_equal(keep[k],out[k],err_msg=k)
        out.update(keep)
        assert set(MAIN+ABLATE)<=set(out) and not (set(MAIN)&set(ABLATE))
        return out,aux
