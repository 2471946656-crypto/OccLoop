"""One-directional stream inference. No labels, file keys or release indicators reach the state."""
import json
import numpy as np
import torch
from b444_policy import MAIN as OLD, TRAD as STATIC, FIXED, HISTORY
from b445_model import predict, restore, RUNS
from b445_filter import traditional, soft, expert, weights, mix, FILTERS
from b445_bank import OUT, TEST, order

ADAPTIVE = tuple(k+s for k,*_ in FILTERS for s in ('','_pure'))
MAIN = (*OLD,'b444',*ADAPTIVE)
MECHANISMS = ('memoryless','empty_history','no_dp','unlimited','linear_trace')
VERIFY = ('b444','dp','fitted','fixed')
METHODS = (*RUNS,'empty_history',*ADAPTIVE)


def transform(x):
    """Separate state trajectories for each imaging draw of each independent stream."""
    n,t,r = x.shape[:3]
    return x.swapaxes(1,2).reshape(n*r,t,*x.shape[3:])


def unroll(x):
    return x.reshape(-1,4,*x.shape[1:]).swapaxes(1,2)


def views(x,period=0):
    if not period:
        return x
    assert len(x)==len(TEST)
    return x[order(period),np.arange(80)[None,:]]


def original(x,period):
    """Undo view ordering for paired, job-aligned reporting."""
    if not period:
        return x
    a = np.empty_like(x)
    a[order(period),np.arange(80)[None,:]] = x
    return a


class StreamPolicies:
    def __init__(self):
        self.models = {k:restore(k) for k in RUNS}
        self.cal = json.loads((OUT/'calibration.json').read_text())

    def scores(self,z,valid):
        """Batch is parallel streams. Frame index t always advances from the same empty start."""
        row = dict(logit=z,valid=valid)
        old = traditional(row)
        p,support = expert(z)
        reference = mix(p,np.exp(weights(support,p.shape[-1])))
        scores = dict(old)
        aux = {}
        anchor = reference.argmax(2)
        for k,(meta,net) in self.models.items():
            score,w = predict(row,meta,net)
            scores[k] = score.argmax(2)
            if k=='memory':
                scores['empty_history'] = predict(row,meta,net,True)[0].argmax(2)
                votes = p.argmax(2)
                same = (votes==votes[:,:,:1]).all(2)
                assert (scores[k][same]==anchor[same]).all()
                prob = soft(np.log(score.clip(min=1.e-60))/self.cal['temperature'][1])
                initial = soft(np.log(reference.clip(min=1.e-60))/self.cal['physical_temperature'][1])
                aux.update(prob=prob,physical_score=initial.max(2),mixture=w,
                           gain=prob.max(2)-np.take_along_axis(prob,anchor[:,:,None],2)[:,:,0],
                           unanimous=same)
        assert set(scores)==set(METHODS)
        out = {k:np.where(valid,v,-1).astype('i1') for k,v in scores.items()}
        out['reference_check'] = np.where(valid,anchor,-1).astype('i1')
        return {**out,**aux}

    def apply(self,logit,ok,period):
        # Move whole jobs before slicing into independent batches. No operation across draws.
        z = views(logit,period)
        v = views(ok,period)
        batches = []
        for i in range(0,len(z),8):
            batch = self.scores(transform(z[i:i+8]),transform(v[i:i+8]))
            batches.append({k:unroll(value) for k,value in batch.items()})
        return {k:original(np.concatenate([r[k] for r in batches]),period) for k in batches[0]}
