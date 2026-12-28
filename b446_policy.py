"""Apply blind policies to one or more streams without labels, identifiers, or a release mask."""
import numpy as np
import torch
from b445_filter import (FILTERS,logprob,logsum,signals,history,soft,weights,mix,adaptive,NG)
from b445_model import restore as previous,scale,limit
from b445_policy import StreamPolicies,ADAPTIVE,MAIN as OLD,transform,unroll
from b446_model import RUNS,restore,inputs,predict,CFG
from b446_features import decide
from b446_bank import rotation

GRID = dict(beta01=.1,beta03=.3,beta05=.5,beta2=2.,beta10=10.,beta30=30.,beta100=100.)
EXTRA = tuple('axis_'+name for name,*_ in FILTERS)
PRIMARY = (*OLD,'b445',*GRID,*EXTRA,'inserted','physical17')
ABLATIONS = ('current','votes_only','no_axis','mask_axis','direct','linear_pair','zero_past')
REPLICATION = dict(inserted='b445',physical17='prior_pool')
OUTPUT_NAMES = {k:('linear_pair' if k=='linear' else k) for k in RUNS}
ALL_METHODS = (*PRIMARY,*OUTPUT_NAMES.values(),'mask_axis','zero_past')
assert len(set(ALL_METHODS))==len(ALL_METHODS)


def arrange(x,reverse=False):
    source = rotation()
    t = np.arange(80)[None,:]
    if not reverse:
        return x[source,t]
    a = np.empty_like(x)
    a[source,t] = x
    return a


@torch.no_grad()
def insert(z,valid,old,controls=True):
    n = z.shape[-1]
    p = np.exp(logprob(z/np.array(CFG['T'][:n]),2))
    support = logprob(logsum(z[:,:,:,:NG],2),2)
    base = weights(support,n)
    now = signals(p,base)
    features = np.concatenate([now,history(now,valid)],3)
    meta,net = old
    log_w = base+limit(net(scale(features,meta)),meta).numpy()
    w = soft(log_w)
    out = dict(inserted=mix(p,w).argmax(2),physical17=mix(p,np.exp(base)).argmax(2))
    if controls:
        for name,kind,rate,beta in FILTERS:
            post = adaptive(support,valid,kind,rate,beta)
            out['axis_'+name] = mix(p,np.exp(weights(post,n))).argmax(2)
    return out,w


class AxisPolicies:
    def __init__(self):
        self.older = StreamPolicies()
        self.original = self.older.models['memory']
        self.models = {k:restore(k) for k in RUNS}

    def scores(self,z,mom,valid):
        data = dict(z=z,mom=mom,valid=valid)
        old = self.older.scores(z[...,:16],valid)
        base,w = insert(z,valid,self.original)
        out = dict(base,b445=old['memory'],**{k:old[k] for k in ADAPTIVE})
        out['check_ref'] = old['reference_check']
        out['check_dp'] = z[...,-1].argmax(2)
        aux = dict(axis_weight=w[...,-1].astype('f'))
        full = inputs(data,'axis')
        for name,(meta,net) in self.models.items():
            prep = full if name in ('axis','again','third','direct','linear') else inputs(data,name)
            pred,prob = predict(prep,meta,net)
            out[OUTPUT_NAMES[name]] = pred.reshape(valid.shape)
            if name=='axis':
                h,available,anchor,k = full
                aux.update(offers=available.reshape(*valid.shape,6),
                           outcomes=prob.reshape(*valid.shape,6,3))
                # Compare old suggestions with all 17 evidence channels retained.
                _,prior_offers,earlier,_ = inputs(data,'no_axis')
                aux['offers16'] = prior_offers.reshape(*valid.shape,6)
                out['mask_axis'] = predict((h,prior_offers,earlier,k),meta,net)[0].reshape(valid.shape)
                out['zero_past'] = predict(inputs(data,'axis',True),meta,net)[0].reshape(valid.shape)
                assert available[np.arange(len(pred)),pred].all()
                assert (prior_offers<=available).all()
        mask = {k:np.where(valid,v,-1).astype('i1') for k,v in out.items()}
        return {**mask,**aux}

    def apply(self,z,mom,valid,switched=False):
        if switched:
            z,mom,valid = map(arrange,(z,mom,valid))
        batches = []
        for i in range(0,len(z),8):
            slab = slice(i,i+8)
            vals = self.scores(transform(z[slab]),transform(mom[slab]),transform(valid[slab]))
            batches.append({k:unroll(v) for k,v in vals.items()})
        joined = {k:np.concatenate([v[k] for v in batches]) for k in batches[0]}
        return {k:arrange(v,True) for k,v in joined.items()} if switched else joined
