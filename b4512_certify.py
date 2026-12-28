"""Post-score constructive audit. Never changes a mask, a score or a bound.

Replay *all* survivors with slack on speed as well as error during candidate
construction only. Export two five-time motions for every ambiguous released
case at the declared cap. The independent verifier checks the original limits.
"""
from itertools import product
import json
import numpy as np
from b4512_grid import CASES, BLOCKS, ERROR, LAWS, OBS, ROOT, SELECT, V, file
from b4512_verify import feasible_link, linked

SLACK = 1.e-9
DIGITS = np.array([[0,*p] for p in product((0,1),repeat=3)])


def observation(law):
    rows = []
    for j in range(BLOCKS):
        with np.load(file(law,j)) as f:
            rows.append(f['restored'][:,SELECT])
    return np.concatenate(rows)


def reconstruct(y,pq,omit):
    """Return five times in entrance order. The untrusted set is interpolated."""
    def project(x,p):
        delta = p-x
        d = np.maximum(np.linalg.norm(delta,axis=-1),1.e-30)
        return x+delta*np.minimum(1.,(ERROR-.5*SLACK)/d)[:,None]
    x = np.empty((len(y),5,2))
    u = np.delete(np.arange(5),omit)
    x[:,0] = project(y[:,0],pq[:,0])
    x[:,-1] = project(y[:,-1],pq[:,1])
    x[:,u[1:3]] = pq
    weight = (OBS[omit]-OBS[omit-1])/(OBS[omit+1]-OBS[omit-1])
    x[:,omit] = x[:,omit-1]+weight*(x[:,omit+1]-x[:,omit-1])
    return x


def construct(law):
    with np.load(ROOT/f'{law}.npz') as f:
        out = dict(f)
    views = observation(law)
    possible = out['reasons']==0
    assert not np.any(out['masks']==4)
    both = out['keep'][:,None] & (out['masks'][:,:,0,-1]==3)
    group,case = np.nonzero(both)
    ids = np.full(both.shape,-1)
    ids[group,case] = np.arange(len(group))
    pos = np.full((len(group),2,5,2,2),np.nan)
    assignment = np.full((len(group),2),-1,'i1')
    examined,old_failures = 0,[]
    for omit in range(1,4):
        use = np.delete(np.arange(5),omit)
        t = OBS[use]
        a,b,c,k = np.nonzero(possible[:,:,:,8*(omit-1):8*omit])
        bits = DIGITS[k]
        order = np.stack([bits,1-bits],-1)
        y = views[a[:,None,None],b[:,None,None],use[None,:,None],order]
        tracks = y.transpose(0,2,1,3).reshape(-1,4,2)
        v = np.repeat(out['cap'][a,b,c],2)
        cert = np.empty((len(tracks),2,2))
        for start in range(0,len(tracks),512):
            rows = np.arange(start,min(start+512,len(tracks)))
            ok,old = linked(tracks[rows],t,v[rows],ERROR-SLACK)
            solved,inner = linked(tracks[rows],t,v[rows]-SLACK,ERROR-SLACK)
            for i,l1,l2,found,ready in zip(rows,old,inner,ok,solved):
                j = i//2
                if not found or not feasible_link(tracks[i],t,v[i],ERROR,l1):
                    old_failures.append(dict(seed=int(out['seed'][a[j]]),case=CASES[b[j]],
                        mode=['declared','prefix'][c[j]],omitted=omit,digits=int(k[j]),
                        track=int(i%2),cap=float(v[i]),positions=tracks[i].tolist(),
                        old_link=l1.tolist(),new_link=l2.tolist(),times=t.tolist(),
                        old_middle_distance_excess=float(np.linalg.norm(l1[1]-l1[0])-v[i]*(t[2]-t[1]))))
                if not ready or not feasible_link(tracks[i],t,v[i],ERROR,l2):
                    raise ArithmeticError('No strict witness for stored survivor',law,omit,i)
            cert[rows] = inner
            examined += len(rows)
        motion = reconstruct(tracks,cert,omit).reshape(-1,2,5,2).transpose(0,2,1,3)
        # First surviving path in the frozen enumeration for each possible exit.
        # Neither reference identity nor the DP decision is used for selection.
        for i in np.flatnonzero((c==0)&both[a,b]):
            m,d = ids[a[i],b[i]],k[i]%2
            if assignment[m,d]<0:
                assignment[m,d] = 8*(omit-1)+k[i]
                pos[m,d] = motion[i]
    if np.any(assignment<0) or not np.isfinite(pos).all():
        raise ArithmeticError('Missing alternative')
    data = dict(seed=out['seed'][group],case=case,observed=views[group,case],
                position=pos,assignment=assignment,truth=out['truth'][group,case],
                dp=out['controls'][group,case,3])
    return data,dict(tracks=examined,initial_failures=old_failures,unverified_after=0)


if __name__=='__main__':
    runs = [construct(law) for law in LAWS]
    records = {k:np.concatenate([d[k] for d,_ in runs]) for k in runs[0][0]}
    np.savez_compressed(ROOT/'alternatives.npz',times=OBS,**records)
    summary = {law:run[1] for law,run in zip(LAWS,runs)}
    print({k:(r['tracks'],len(r['initial_failures'])) for k,r in summary.items()})
    (ROOT/'precision.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',
                                      encoding='utf-8',newline='\n')
