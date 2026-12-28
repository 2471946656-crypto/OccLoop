"""Predeclared paired evaluation, including failures of the physical premises."""
import json
import math
import numpy as np

from b457_grid import ROOT, STAMP, EPS, METHODS, LAW, BLOCKS, POLICY, file, P
from b457_policy import predict


def index(law,policy,condition):
    """Returns a list (per intervention) of the variant and timestamp at each slot."""
    ids = POLICY[policy]
    if law=='X':
        slots = np.array([[0,0,0,1,0],[1,0,1,1,1]])
        if condition=='two':
            ids = np.delete(ids,2)
            slots = np.delete(slots,2,axis=1)
    elif condition=='clean':
        slots = np.zeros((1,len(ids)),int)
    else:
        slots = np.zeros((3,len(ids)),int)
        slots[np.arange(3),1+np.arange(3)] = 1 if condition=='ghost' else 2
    return slots,ids


def score(x,t,truth,actual):
    """x is [carrier, paired repetition, slot, point, direction]."""
    count,reps = x.shape[:2]
    sets = x.reshape(-1,*x.shape[2:])
    chunks = [predict(sets[i:i+64],t) for i in range(0,len(sets),64)]
    pred,vote,invalid = [np.concatenate(a) for a in zip(*chunks)]
    real = actual.reshape(sets.shape)
    # Verify a bijection of maximum residual <= EPS. Every reliable pair
    # has physical spacing >= .38, so such a bijection is necessarily unique.
    distance = np.linalg.norm(sets[:,:,None]-real[:,:,P],axis=-1).max(3).min(2)
    reliable = distance<=EPS
    premise = reliable[:,0]&reliable[:,-1]&((~reliable[:,1:-1]).sum(1)<=1)
    return dict(pred=pred.reshape(count,reps,-1),label=truth,
                vote_majority=vote.reshape(count,reps),inconsistent=invalid.reshape(count,reps),
                premise=premise.reshape(count,reps),residual=distance.reshape(count,reps,-1))


def record(law,policy,condition,z,actual,truth):
    slots,ids = index(law,policy,condition)
    x = z[:,slots,ids]
    y = np.broadcast_to(truth,x.shape[:2])
    trajectory = np.broadcast_to(actual[:,:,ids],x.shape)
    return score(x,STAMP[ids],y,trajectory)


def outcomes(report,k):
    pred = report['pred'][:,:,k]
    return (pred!=report['label'])|(pred<0)|(report['label']<0)


def summary(report,keep):
    valid = report['premise'][keep]
    y = report['label'][keep]
    row = dict(carriers=len(y),events=int(y.size),premise=int(valid.sum()),
               missing_reference=int((y<0).sum()),
               vote_fallback=int((~report['vote_majority'][keep]).sum()),
               inconsistent=int(report['inconsistent'][keep].sum()))
    for k,method in enumerate(METHODS):
        p = report['pred'][keep,:,k]
        err = outcomes(report,k)[keep]
        gave = (p>=0)
        row[method] = dict(wrong_returned=int((err&gave).sum()),abstain=int((~gave).sum()),
                           failures=int(err.sum()),any_failure=int(err.any(1).sum()),
                           always_failure=int(err.all(1).sum()),failure_premise=int((err&valid).sum()),
                           wrong_premise=int((err&valid&gave).sum()))
    return row


def compare(row,mask):
    a,b = [outcomes(row,METHODS.index(name))[mask].any(1) for name in ['trim_dp','vote']]
    gains,losses = int((a&~b).sum()),int((~a&b).sum())
    n = gains+losses
    p = min(1.,2*sum(math.comb(n,j) for j in range(min(gains,losses)+1))/2**n)
    return dict(n=len(a),saved=gains,harmed=losses,net=gains-losses,p=p)


def source(law):
    rows = []
    same = dict(planned=0,spread=0)
    for j in range(BLOCKS):
        with np.load(file(law,j)) as f:
            if law=='X':
                assert (f['truth'][:,0]!=f['truth'][:,1]).all()
                frames = f['frames']
                for policy in POLICY:
                    slots,ids = index(law,policy,'two')
                    bank = frames[:,slots,ids]
                    same[policy] += int((bank[:,0]==bank[:,1]).all((1,2,3,4)).sum())
            rows.append([f[k] for k in ('keep','restored','actual','truth','seed')])
    return [np.concatenate(q) for q in zip(*rows)],same


def run():
    results,tests = {},{}
    for law in LAW:
        arrays,same = source(law)
        keep,z,actual,truth,seeds = arrays
        assert len(keep)==240 and keep.sum()==216
        output = dict(keep=keep,seed=seeds,methods=METHODS)
        stats = {}
        if law=='X':
            stats['equal_two_shot_pixels'] = same
        for policy in POLICY:
            for cond in (('two','three') if law=='X' else ('clean','ghost','spin')):
                report = record(law,policy,cond,z,actual,truth)
                key = policy+'_'+cond
                row = dict(released=summary(report,keep),all=summary(report,np.ones_like(keep)))
                if law=='X' and cond=='two':
                    row['identical_two_shot_predictions'] = int((report['pred'][:,0]==report['pred'][:,1]).all(1).sum())
                if law in ('R','I') and cond!='clean' and policy=='planned':
                    tests[law+'_'+cond] = compare(report,keep)
                stats[key] = row
                output.update({key+'_'+name:arr for name,arr in report.items()})
                print(law,key,row['released']['vote']['failures'],
                      row['released']['conditional']['failure_premise'],flush=True)
        np.savez_compressed(ROOT/(law+'.npz'),**output)
        results[law] = stats
    lower = 0.
    for j,row in enumerate(sorted(tests.values(),key=lambda z:z['p'])):
        lower = max(lower,min(1.,row['p']*(len(tests)-j)))
        row['holm'] = lower
    results['primary'] = tests
    results['replace'] = (all(row['net']>0 and row['holm']<=.05 for row in tests.values()) and
                          all(results[n]['planned_clean']['released']['vote']['failures']<=
                              results[n]['planned_clean']['released']['trim_dp']['failures'] for n in ('R','I')))
    (ROOT/'results.json').write_text(json.dumps(results,indent=1)+'\n',encoding='utf8')


if __name__=='__main__':
    run()
