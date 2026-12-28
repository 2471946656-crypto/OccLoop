"""Retrospective robust exposure counts. No per-window coordinates written."""
import json
import numpy as np

from b454_audit import PATH, ARCHIVE, sequence, nested, ROOT as BUDGET
from b454_budget import grid, dense_minimum, feasible_graph, shortest
from b455_fault import thresholds, cover, violation, conflict, check

ROOT = BUDGET.parent/'fault'
MODES = {'clean':(0,0),'lost':(1,0),'bad':(0,1),'both':(1,1)}


def prefix_optimum(last, demand):
    """Independent integer difference constraints via longest-path relaxation.

    S[i] counts exposures through time i. 0 <= S[i]-S[i-1] <= 1.
    For an ambiguous i,j require S[j-1] >= S[i]+demand.
    """
    n,t = last.shape
    k = np.arange(t-1)
    left = last[:,1:]
    feasible = ((left<0)|(k-left>=demand)).all(1)
    y = np.zeros((n,t-1),int)
    for _ in range(t):
        val = np.take_along_axis(y,np.maximum(left,0),axis=1)+demand
        step = np.maximum(y,np.where((left>=0)&feasible[:,None],val,0))
        step = np.maximum.accumulate(step,axis=1)
        new = k+np.maximum.accumulate((step-k)[:,::-1],axis=1)[:,::-1]
        if np.array_equal(new,y):
            break
        y = new
    else:
        raise AssertionError('difference constraints did not converge')
    assert (y[:,0]==0).all() and ((np.diff(y,axis=1)==0)|(np.diff(y,axis=1)==1)).all()
    return np.where(feasible,y[:,-1],-1)


def schedules(gap,pair):
    fixed = dict(nested(gap,pair))
    first = fixed[2]
    i = np.argmax(np.diff(first))
    fixed[3] = np.sort(np.r_[first,(first[i]+first[i+1])//2])
    return dict(sorted(fixed.items()))


def audit_batch(x,v,lo,hi,pair):
    size, length = x.shape[:2]
    g = feasible_graph(lo,hi,v)
    full = np.where((~g)&np.triu(np.ones((length,length),bool),1),
                    np.arange(length)[None,:,None],-1).max(1)
    fast,_,probes = thresholds(x,np.arange(length),v)
    np.testing.assert_array_equal(full,fast)
    fixed = schedules(length-1,pair)
    out = dict(probes=probes)
    endpoint = g[:,0,-1]
    old = np.zeros(size,int)
    for name,(h,b) in MODES.items():
        demand = 1+h+2*b
        optimum = prefix_optimum(full,demand)
        for k,row in enumerate(fast.tolist()):
            times,witness = cover(row,demand)
            if witness is not None:
                assert optimum[k]==-1 and times is None
            else:
                assert len(times)==optimum[k]
                assert violation(row,[0,*times,length-1],demand) is None
        if name=='clean':
            np.testing.assert_array_equal(optimum,shortest(g))
        assert ((optimum<0)|((old>=0)&(optimum>=old))).all()
        old = optimum
        out[name] = optimum
        for budget,ids in fixed.items():
            used = np.zeros(length,int)
            used[ids] = 1
            cumulative = used.cumsum()
            # Compute all-interval coverage directly, independent of the compressed scan.
            hits = cumulative[None,:]-used[None,:]-cumulative[:,None]
            valid = (g | np.tri(length,dtype=bool) | (hits>=demand)).all((1,2))
            assert ((~valid)|((optimum>=0)&(optimum<=budget))).all()
            if budget==length-2:
                np.testing.assert_array_equal(valid,optimum>=0)
            if budget<demand:
                np.testing.assert_array_equal(valid,endpoint)
                np.testing.assert_array_equal((optimum>=0)&(optimum<=budget),endpoint)
            out[name+'_'+str(budget)] = valid
    return out


def summary(out):
    total = len(out['probes'])
    stats = dict(total=total,max_probes=int(out['probes'].max()))
    for name,(h,b) in MODES.items():
        cost = out[name]
        ok = cost[cost>=0]
        row = dict(lost=h,bad=b,possible=len(ok),impossible=total-len(ok),
                   median_if_possible=float(np.median(ok)) if len(ok) else None,
                   histogram=np.bincount(ok).tolist(),nested={},optimal={})
        for key,value in out.items():
            if key.startswith(name+'_'):
                k = key.split('_')[1]
                row['nested'][k] = int(value.sum())
                row['optimal'][k] = int((ok<=int(k)).sum())
        stats[name] = row
    return stats


def merge(rows):
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}


def run(archive,name):
    records = {label:[] for label in ['reference','anonymous']}
    witnesses = 0
    for trial,(raw,keep,seed,gap,pair) in enumerate(sequence(archive,name)):
        x = raw[keep,4:5+gap]
        ref = np.linalg.norm(np.diff(x,axis=1),axis=3).max((1,2))
        # An independent permutation at every time. Only the scalar ref uses stored IDs.
        p = np.random.default_rng([45503,*seed]).random(x.shape[:-1]).argsort(2)
        anon = np.take_along_axis(x,p[:,:,:,None],axis=2)
        rows = {label:[] for label in records}
        step = 6 if x.shape[2]==5 else 48
        found = False
        for start in range(0,len(x),step):
            batch = anon[start:start+step]
            v = ref[start:start+step]
            lo,hi = grid(batch)
            for mode,cap in [('reference',v),('anonymous',dense_minimum(lo))]:
                part = audit_batch(batch,cap,lo,hi,pair)
                rows[mode].append(part)
                if mode=='reference' and not found:
                    # Record-level constructive check on a clean identifiable fixed pair
                    # for which an unflagged replacement can manufacture an ambiguity.
                    hits = np.flatnonzero(part['clean_2']&~part['bad_2'])
                    if len(hits):
                        k = hits[0]
                        w = conflict(batch[k],range(gap+1),cap[k],[0,*pair,gap],1,0)
                        assert check(**w['received'])['status']=='ambiguous'
                        assert w['exit_to_entry'][0]!=w['exit_to_entry'][1]
                        for path in w['paths_in_entrance_order']:
                            assert np.linalg.norm(np.diff(path,axis=0),axis=2).max()<=cap[k]+1.1e-10
                        found = True
                        witnesses += 1
        for mode in records:
            records[mode].append(merge(rows[mode]))
        print(name,trial+1,len(x),flush=True)
    earlier = json.loads((BUDGET/'results.json').read_text())[name]
    stats = dict(records_with_constructive_witness=witnesses)
    for mode,rows in records.items():
        rec = summary(merge(rows))
        assert rec['clean']['histogram']==earlier[mode]['histogram']
        assert rec['clean']['nested']['2']==earlier[mode]['fixed']
        rec['trials'] = [summary(row) for row in rows]
        stats[mode] = rec
    return stats


if __name__=='__main__':
    stats = {k:run(a,k) for k,a in [('trios',PATH),('zef',ARCHIVE)]}
    (ROOT/'results.json').write_text(json.dumps(stats,indent=1)+'\n',encoding='utf8')
