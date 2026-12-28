"""B44.2 predictions from a single camera bundle. No scene metadata at the policy boundary."""
import json
import torch
import numpy as np
from b44_policy import Policy as Previous, score_rows
from b44_evidence import evidence
from b44_model import values, posterior, protect
from b442_dev import OUT
from b442_path import infer
from b442_cal import RUNS, kinetic, columns, mix, restore


class JointPolicy:
    def __init__(self):
        self.previous = Previous()
        self.models = {name:restore(name) for name in RUNS}
        self.setting = json.loads((OUT/'classical.json').read_text())[0][-1]
        self.expanded = json.loads((OUT/'expanded.json').read_text())[0][-1]
        self.cal = json.loads((OUT/'calibration.json').read_text())

    @torch.no_grad()
    def __call__(self,c):
        row = evidence(c)
        table = row['score']
        ok = row['valid']
        base,aux = score_rows(row,self.previous.config,self.previous.nets)
        out = {k:base[k] for k in ('dp','fitted','linear','cubic','smooth','bounded','phase',
               'geogrid','anisodp','b432','vote','borda','base','tuned','b42','b44','direct','unrestricted')}
        more = {k:aux[k] for k in ['ok','allow8','allow10','confidence']}
        net,meta = self.models['rank']
        for field,k in [('grids','newgrid'),('anisotropic','newaniso')]:
            out[k] = row[field][:,meta['controls'][field][0][3]]
        out['kinetic'] = kinetic(c,self.setting).argmax(1)
        out['kinetic_hard'] = kinetic(c,self.setting,True).argmax(1)
        out['expanded'] = kinetic(c,self.expanded).argmax(1)
        rank = values(table,net,meta)
        params = self.cal['rank']
        q = posterior(rank,params['temperature'])
        out['rank'] = protect(row,q,params['cut'])
        out['rank_open'] = rank.argmax(1)
        out['rank_top'] = np.where(aux['allow10'],rank,-np.inf).argmax(1)
        for name,(net,_) in self.models.items():
            if name=='rank':
                continue
            cfg = self.cal[name]
            z = infer(net,c)
            x = columns(z,rank,table)
            prob = mix(x,cfg['w'])
            out[name] = prob.argmax(1)
            out[name+'_solo'] = z.argmax(1)
            if name=='joint':
                out['top10'] = np.where(aux['allow10'],prob,-1.).argmax(1)
                out['top8'] = np.where(aux['allow8'],prob,-1.).argmax(1)
                out['without_direct_dp'] = mix(x[:,:,:2],cfg['without_dp']).argmax(1)
                for key,mode,hard in [('hard',None,True),('shared_path','shared',False),
                                      ('separate_path','separate',False)]:
                    zz = infer(net,c,mode,hard)
                    out[key] = mix(columns(zz,rank,table),cfg[key]).argmax(1)
                i = np.arange(len(c))
                more.update(prob=prob,track_logits=z,rank_logits=rank,
                            dp_cost=table[:,:,-2:],initial_new=prob[i,base['b44']],
                            gain=prob.max(1)-prob[i,base['b44']])
        return {k:np.where(ok,v,-1).astype('i1') for k,v in out.items()},more
