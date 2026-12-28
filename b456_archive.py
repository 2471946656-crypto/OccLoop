"""External replay. Reference ordering is used to determine retrospective physical limits."""
from functools import lru_cache
import json
import numpy as np
from b454_audit import sequence, PATH, ARCHIVE
from b455_audit import MODES, schedules
from b456_clearance import schedule, coefficient, GUARD
from b456_geometry import linear_limits, check_gap, ROOT


@lru_cache(maxsize=None)
def template(gap,r,hop):
    """Only the largest admissible step matters on a uniform grid."""
    if hop<0:
        return -1
    # n=2 with the half rule gives allowed displacement 0.5*spacing.
    result = schedule(np.arange(gap+1),2,1.,2*hop+1.,lost=r-1,rule='half')
    return -1 if result['interiors'] is None else result['interiors']


def audit(x,pair):
    length,n = x.shape[1:3]
    gap = length-1
    t = np.arange(length)
    v,d = linear_limits(x,t)
    # Zero clearance has no certificate in this class, including stationary coincidences.
    out = dict(zero_d=d<=0,zero_v=v==0)
    ref = schedules(gap,pair)
    for rule in ('half','endpoint','sharp'):
        c = coefficient(n,rule)
        ok = t[None,1:]*v[:,None] < c*d[:,None]*(1-GUARD)
        hop = ok.sum(1)
        hop[d<=0] = -1
        out[rule+'_hop'] = hop
        for mode,(h,b) in MODES.items():
            r = 1+h+2*b
            name = rule+'_'+mode
            out[name] = np.array([template(gap,r,int(z)) for z in hop])
            for k,ids in ref.items():
                stride = min(r,len(ids)-1)
                span = (ids[stride:]-ids[:-stride]).max()
                valid = hop>=span
                out[name+'_'+str(k)] = valid
                assert ((~valid)|((out[name]>=0)&(out[name]<=k))).all()
                if k==gap-1:
                    np.testing.assert_array_equal(valid,out[name]>=0)
    for mode in MODES:
        costs = [out[a+'_'+mode] for a in ['half','endpoint','sharp']]
        for a,b in zip(costs,costs[1:]):
            assert ((a<0)|((b>=0)&(b<=a))).all()

    # Independently enumerate every wrong permutation on every qualifying hop,
    # including many hops outside the optimum schedule.
    checked = 0
    comparisons = 0
    smallest = None
    c = coefficient(n)
    for step in range(1,length):
        take = np.flatnonzero(out['sharp_hop']>=step)
        if not len(take):
            break
        for start in range(0,len(take),48):
            batch = take[start:start+48]
            a = x[batch,:-step].reshape(-1,n,x.shape[-1])
            z = x[batch,step:].reshape(-1,n,x.shape[-1])
            predicted = c*d[batch]**2-(step*v[batch])**2/c
            need = np.repeat(predicted,length-step)
            assert (need>0).all()
            minimum,total = check_gap(a,z,need)
            smallest = minimum if smallest is None else min(smallest,minimum)
            checked += len(a)
            comparisons += total
    return out,dict(qualifying_hops=checked,wrong_permutations=comparisons,min_slack=smallest)


def summary(out):
    s = dict(total=len(out['zero_d']),zero_clearance=int(out['zero_d'].sum()),
             stationary=int(out['zero_v'].sum()))
    for rule in ['half','endpoint','sharp']:
        s[rule] = table = {}
        for mode in MODES:
            name = rule+'_'+mode
            cost = out[name]
            finite = cost[cost>=0]
            row = dict(possible=len(finite),impossible=len(cost)-len(finite),
                       median=float(np.median(finite)) if len(finite) else None,
                       histogram=np.bincount(finite).tolist(),fixed={},optimal={})
            for key,data in out.items():
                if key.startswith(name+'_'):
                    j = key.split('_')[-1]
                    row['fixed'][j] = int(data.sum())
                    row['optimal'][j] = int((finite<=int(j)).sum())
            table[mode] = row
    return s


def collect(archive,name):
    tables,checks,trials = [],[],[]
    for k,(raw,keep,seed,gap,pair) in enumerate(sequence(archive,name)):
        x = raw[keep,4:5+gap]
        table,check = audit(x,pair)
        trials.append(dict(n=x.shape[2],**summary(table),**check))
        tables.append(table)
        checks.append(check)
        print(name,k+1,check['qualifying_hops'],flush=True)
    overall = summary({k:np.concatenate([row[k] for row in tables]) for k in tables[0]})
    overall['trials'] = trials
    for key in ('qualifying_hops','wrong_permutations'):
        overall[key] = sum(z[key] for z in checks)
    return overall


if __name__=='__main__':
    stats = {name:collect(file,name) for name,file in [('trios',PATH),('zef',ARCHIVE)]}
    (ROOT/'results.json').write_text(json.dumps(stats,indent=1)+'\n',encoding='utf8')
