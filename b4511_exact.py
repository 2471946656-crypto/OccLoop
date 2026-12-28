"""Post-score precision audit. Do not change the locked estimates.

All 2AB spatial coordinates are integer multiples of 1/1000. Sweep every
identity path with integer-valued energy, and rank the selected geometric
score by rational squared ratios including ties. No model update.
"""
import argparse
from fractions import Fraction
from itertools import product
from pathlib import Path
import json
import numpy as np
from b4511_forecast import ROOT,PATH,blocks,save,anonymize,prefix_tracks,probability,spacing,linear_limits
from b4511_score import TAGS,observations,evaluate,inference
from b4511_recheck import independent_auc

T = np.array([0,3,4,5,8])
UNIT = 12
LCM = 60
MULT = UNIT**2*LCM
MAX = np.iinfo(np.int64).max


def integer_units(x):
    # Integer scale only. No assertion of metrological accuracy.
    d = x*1000
    if np.any(d!=np.rint(d)) or d.min()<0 or d.max()>1000:
        raise ValueError('The integer audit requires observations on the 0.001 grid')
    return d.astype(np.int64)


def costs(centers,indices):
    # If f is the 15-Hz interval in frames, v=15*dx/f. The smooth term
    # coefficient is 0.08*15**3=270. Scaling energy by MULT*1000**2
    # clears all slot denominators. Per-axis absolute displacement <= 1000.
    durations = np.diff(T[indices])
    adjacent = durations[1:]+durations[:-1]
    assert (UNIT%durations==0).all() and (LCM%adjacent==0).all()
    assert 4*4*15*MULT*1000**2+4*3*270*LCM*(2*UNIT*1000)**2<MAX
    opt = np.full((len(centers),2,2),MAX,np.int64)
    for path in product((0,1),repeat=len(indices)-1):
        z = centers[:,indices].copy()
        for i,b in enumerate(path,1):
            if b:
                z[:,i] = z[:,i,::-1].copy()
        disp = z[:,1:]-z[:,:-1]
        move = np.sum((disp*disp).sum((2,3))*(15*MULT//durations),axis=1)
        delta = np.diff(disp*(UNIT//durations)[None,:,None,None],axis=1)
        acc = np.sum((delta*delta).sum((2,3))*(270*LCM//adjacent),axis=1)
        value = np.stack([move,move+acc],axis=1)
        opt[:,:,path[-1]] = np.minimum(opt[:,:,path[-1]],value)
    return opt


def exact(centers):
    full = costs(centers,np.arange(5))
    trims = np.min([costs(centers,np.delete(np.arange(5),j)) for j in (1,2,3)],axis=0)
    # The cost difference of the swapped and unswapped two-slot mappings
    # is twice the dot product of the point separation vectors.
    d = centers[:,:,1]-centers[:,:,0]
    def flip(a,b):
        return np.sum(d[:,a]*d[:,b],axis=-1)<0
    ch = [flip(0,k)^flip(k,4) for k in (1,2,3)]
    vote = np.sum(ch,axis=0)>=2
    seq = np.logical_xor.reduce([flip(i,i+1) for i in range(4)])
    decisions = np.column_stack([seq,full[:,1].argmin(1),trims.argmin(2),vote]).astype(bool)
    ties = np.column_stack([full[:,1,0]==full[:,1,1],trims[:,:,0]==trims[:,:,1]])
    return decisions,ties


def geometric_ranks(track):
    # Exact relative order of c D_entry / (5 V_mean). The constant is
    # immaterial, and floors are 0.1 on the integer spatial scale.
    delta = track[:,-1]-track[:,0]
    gap = track[:,-1,0]-track[:,-1,1]
    u = np.maximum((gap*gap).sum(1)*100,1)
    v = np.maximum((delta*delta).sum(2).max(1)*100,16)
    values = [Fraction(int(a),int(b)) for a,b in zip(u,v)]
    rank = {z:i for i,z in enumerate(sorted(set(values)))}
    return np.array([rank[z] for z in values])


def fitted_scores(order,model):
    """Use exact two-slot matches first, leaving the regression weights fixed."""
    q=order/1000.
    v,d=linear_limits(q,np.arange(5))
    now=q[:,-1]
    avg=(now-q[:,0])/4
    last=np.linalg.norm(now-q[:,-2],axis=2).max(1)
    drift=np.linalg.norm(avg,axis=2).max(1)
    acc=np.linalg.norm(np.diff(q,n=2,axis=1),axis=3).max((1,2))
    _,proj=linear_limits(np.stack([now,now+8*avg],axis=1),np.array([0,8]))
    enter=spacing(now)
    cap=lambda v:np.maximum(v,.0001)
    ratio=lambda a,b:(np.pi/4)*cap(a)/(5*cap(b))
    a=np.column_stack([ratio(d,v),ratio(enter,last),ratio(proj,v),ratio(enter,drift),
                       cap(enter)/cap(spacing(q[:,0])),cap(v),cap(enter),cap(acc),cap(d)/cap(enter)])
    return probability(np.log(a),model)


def run(archive):
    model = json.loads((ROOT/'model.json').read_text(encoding='utf8'))
    assert model['rule']=='entry_mean'
    report = json.loads((ROOT/'results.json').read_text(encoding='utf8'))
    with np.load(ROOT/'masks.npz',allow_pickle=False) as db:
        mask = db['n2']
    combined = []
    for j,x in blocks(archive,2):
        vectors = integer_units(x)
        row = evaluate(x,j,model)
        y = row['qualified']
        obs,truth = observations(vectors,j)
        errors,ties = [],[]
        for k in range(4):
            b = obs.copy()
            if k:
                b[:,k] = b[:,k-1]
            est,tie = exact(b)
            errors.append(est!=truth[:,None])
            ties.append(tie)
        err = np.stack(errors,axis=1)
        pre,_ = anonymize(x[:,:5],np.random.default_rng([451102,2,j]))
        # Preserve the locked prefix assignments for a pure score-tie comparison.
        track = integer_units(prefix_tracks(pre))
        exact_order = prefix_tracks(integer_units(pre))
        stable = (track==exact_order).all((1,2,3))
        combined.append(dict(err=err,changed=(err!=row['errors']),ties=np.stack(ties,axis=1),
                             unstable=~stable,qualified=y,geo=geometric_ranks(track),
                             geo_order=geometric_ranks(exact_order),refit_free=fitted_scores(exact_order,model),
                             logistic=row['logistic']))
    out = dict(methods=TAGS,tie_columns=['dp','trim_speed','trim_dp'])
    for part,masks in [('released',mask),('all',np.ones_like(mask))]:
        a = {k:np.concatenate([row[k][use] for row,use in zip(combined,masks)]) for k in combined[0]}
        e = a['err']
        results = []
        complete = []
        for row,use,rr in zip(combined,masks,report[part]['recordings']):
            r = independent_auc(row['qualified'][use],row['geo'][use])
            q = independent_auc(row['qualified'][use],row['logistic'][use])
            results.append(dict(flags=rr['flags'],auc=dict(geometry=r,logistic=q)))
            complete.append(dict(flags=rr['flags'],auc=dict(
                geometry=independent_auc(row['qualified'][use],row['geo_order'][use]),
                logistic=independent_auc(row['qualified'][use],row['refit_free'][use]))))
        out[part] = dict(windows=len(e),changed_prefix_orders=int(a['unstable'].sum()),
            decisions_changed=a['changed'].sum((0,1)).tolist(),exact_exit_cost_ties=a['ties'].sum((0,1)).tolist(),
            group_errors=e.any(1).sum(0).tolist(),group_errors_qualified=e[a['qualified']].any(1).sum(0).tolist(),
            by_case=e.sum(0).T.tolist(),score_ties_only=inference(results)['rank_comparison'],
            score_and_prefix_ties=inference(complete)['rank_comparison'])
    return out


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,default=PATH)
    result=run(ap.parse_args().archive)
    save(result,ROOT/'precision.json')
    print(json.dumps(result))
