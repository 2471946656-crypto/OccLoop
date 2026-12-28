"""Policy boundary. Inputs are single observed bundles with no domain or release flags."""
import numpy as np
import torch
from b44_model import (RULES, KINDS, choices, permitted, best_allowed, values, posterior, protect,
                       decision, restore)
from b44_evidence import evidence


def score_rows(row,config,nets):
    costs = row['score']
    valid = row['valid']
    table = choices(costs)
    i = np.arange(len(table))
    pred = dict(zip(RULES,table.T))
    pred['b432'] = row['initial']
    pred['geogrid'] = row['grids'][:,config['controls']['grids'][0][3]]
    pred['anisodp'] = row['anisotropic'][:,config['controls']['anisotropic'][0][3]]
    # 6 hand-crafted interpolation rules plus raw DP and boundary-velocity-fitted DP.
    geo = table[:,2:]
    votes = np.eye(6,dtype=int)[geo].sum(1)
    borda = costs[:,:,2:].argsort(1).argsort(1).sum(2)
    pred['vote'] = (votes*100-borda).argmax(1)
    pred['borda'] = borda.argmin(1)
    aux = dict(ok=valid)
    for k in KINDS:
        z = values(costs,nets[k],config[k])
        if k=='method':
            pred[k] = best_allowed(z,costs,k)
            continue
        prob = posterior(z,config[k]['temperature'])
        cut = config[k]['cut']
        n = 8 if k=='eight' else 10
        if k=='full':
            pred['direct'],gain = decision(row,prob)
            pred['b44'] = protect(row,prob,cut)
            pred['masked'] = protect(row,prob,cut,8)
            pred['unrestricted'] = prob.argmax(1)  # offline diagnostic only
            aux.update(prob=prob,expected_gain=gain,allow8=permitted(costs,8),allow10=permitted(costs),
                       confidence=prob[i,pred['b44']],initial_confidence=prob[i,pred['b432']])
        else:
            key = 'linear_rank' if k=='linear' else k
            assert key not in pred
            pred[key] = protect(row,prob,cut,n)
            pred[key+'_direct'] = best_allowed(z,costs,k)
    pred = {k:np.where(valid,v,-1).astype('i1') for k,v in pred.items()}
    return pred,aux


class Policy:
    def __init__(self):
        self.config,self.nets = restore()

    @torch.no_grad()
    def __call__(self,measurements):
        return score_rows(evidence(measurements),self.config,self.nets)
