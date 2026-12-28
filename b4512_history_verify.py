"""Integer verification of full prefix extensions, independent of the search code."""
from hashlib import sha256
from math import isqrt
from pathlib import Path
import json
import numpy as np
from b4512_paircheck import within

ROOT = Path('b45/lenses')
TICKS = np.array([-4,-3,-2,-1,0,3,4,5,8])
BITS = np.array([[0,(k>>2)&1,(k>>1)&1,k&1] for k in range(8)])


def check_positive(y,dt,z):
    return (np.isfinite(z).all() and
            all(within(a,b,.020) for a,b in zip(y,z)) and
            all(within(a,b,.16,int(k)) for a,b,k in zip(z,z[1:],dt)))


def check_negative(y,dt,u):
    """Obstruction from an arbitrary sequence of two-dimensional edge vectors."""
    if not np.isfinite(u).all() or len(u)!=len(dt):
        return False
    frac = [float(v).as_integer_ratio() for v in [*y.flat,*u.flat,.020,.16]]
    unit = max(d for n,d in frac)
    values = [n*(unit//d) for n,d in frac]
    n = 2*len(y)
    pts = [values[i:i+2] for i in range(0,n,2)]
    edge = [values[i:i+2] for i in range(n,len(values)-2,2)]
    error,v = values[-2:]
    def norm_up(a,b):
        d = a*a+b*b
        return (1+isqrt(d-1)) if d else 0
    left = sum(p*(b[0]-a[0])+q*(b[1]-a[1]) for a,b,(p,q) in zip(pts,pts[1:],edge))
    diff = sum(norm_up(p-a,q-b) for (p,q),(a,b) in zip(edge+[(0,0)],[(0,0)]+edge))
    travel = sum(int(step)*norm_up(*row) for step,row in zip(dt,edge))
    return 4*left > 4*error*diff + v*travel


def prefix_order(p):
    """Verify every necessary backward hop. 0.16/4+2*0.020 == 0.080 exactly."""
    order = [0]
    for j in range(4,0,-1):
        ok = [bit for bit in (0,1) if all(within(p[j,k],p[j-1,k^bit],.080) for k in (0,1))]
        if len(ok)!=1:
            return None
        order.append(order[-1]^ok[0])
    return order[:0:-1]


def prepare():
    """Generate a canonical index of exactly the assignments requiring new checks."""
    tracks,labels,entries = [],[],[]
    assumed = dict(R=0,B=0)
    unique = dict(R=0,B=0)
    with np.load(ROOT/'design.npz') as f:
        slots = f['select']
    for law in ('R','B'):
        with np.load(ROOT/f'{law}.npz') as f:
            out = dict(f)
        for block in range(12):
            with np.load(ROOT/'bank'/f'{law}{block:02d}.npz') as f:
                raw,actual,peak = f['restored'],f['actual'],f['peak']
            for k in range(20):
                a = block*20+k
                if not out['keep'][a]:
                    continue
                p = raw[k,:5]
                valid = (peak[k]<=.16 and all(any(all(within(z[j],q[j^bit],.020)
                          for j in (0,1)) for bit in (0,1)) for z,q in zip(p,actual[k,:5])))
                assumed[law] += int(valid)
                before = prefix_order(p)
                unique[law] += int(before is not None)
                for case in range(7):
                    if out['masks'][a,case,0,3]!=3:
                        continue
                    record = len(entries)
                    entries.append((int(out['seed'][a]),case,int(out['truth'][a,case]),
                                    int(out['controls'][a,case,3]),int(valid),int(before is not None)))
                    if before is None:
                        continue
                    for column in np.flatnonzero(out['reasons'][a,case,0]==0):
                        skip = int(column)//8+5
                        ids = np.delete(np.r_[np.arange(4),slots[case]],skip)
                        order = np.r_[before,BITS[column%8]]
                        index = np.stack([order,1-order])
                        tracks.append(raw[k,ids,index])
                        labels.append((record,int(column)))
    return (np.stack(tracks),np.array(labels),np.array(entries),
            dict(valid_prefix_groups=assumed,unique_prefix_groups=unique))


def summarize(entries,indices,status,law,subset):
    # Lower set = constructive witness. Upper set = not ruled out.
    lower = np.zeros((len(entries),2),bool)
    upper = np.zeros_like(lower)
    for (i,column),(a,b) in zip(indices,status):
        lower[i,column%2] |= bool(a==b==1)
        upper[i,column%2] |= bool(min(a,b)>=0)
    upper[entries[:,5]==0] = True
    sel = (entries[:,0]//100000==(812 if law=='R' else 813)) & ((entries[:,1]<4)==(subset=='primary'))
    lo,hi = lower[sel],upper[sel]
    seed,case,truth,dp,valid,unique = entries[sel].T
    err = truth!=dp
    both = lo.all(1)
    fixed = (hi.sum(1)==1)&lo.any(1)
    empty = ~hi.any(1)
    unknown = ~(both|fixed|empty)
    wrong = fixed & (lo.argmax(1)!=truth)
    discarded = ~hi[np.arange(len(truth)),truth]
    return dict(ambiguous_before=len(lo),verified_both=int(both.sum()),
                singleton=int(fixed.sum()),empty=int(empty.sum()),unresolved=int(unknown.sum()),
                wrong_singleton=int(wrong.sum()),invalid_assumptions=int((valid==0).sum()),
                true_excluded=int(discarded.sum()),dp_errors=int(err.sum()),
                dp_errors_with_both=int((err&both).sum()),
                dp_errors_unresolved=int((err&unknown).sum()),
                fixed_helped=int((err&fixed&~wrong).sum()),fixed_harmed=int((wrong&~err).sum()),
                changes=[dict(seed=int(x),case=int(k),dp_wrong=bool(b))
                         for x,k,b in zip(seed[fixed],case[fixed],err[fixed])])


def audit():
    y,idx,entry,counts = prepare()
    path = ROOT/'history.npz'
    with np.load(path) as f:
        np.testing.assert_array_equal(idx,f['index'])
        np.testing.assert_array_equal(entry,f['record'])
        z,tag = f['witness'],f['status']
    if tag.shape!=y.shape[:2] or z.shape!=y.shape or not np.isin(tag,[-1,0,1]).all():
        raise ValueError('Invalid evidence')
    for i,(_,col) in enumerate(idx):
        dt = np.diff(np.delete(TICKS,5+col//8))
        for k in (0,1):
            if tag[i,k]==1 and not check_positive(y[i,k],dt,z[i,k]):
                raise ValueError('Bad constructive witness',i,k)
            if tag[i,k]==-1 and not check_negative(y[i,k],dt,z[i,k,:-1]):
                raise ValueError('Bad separating witness',i,k)
    stats = {law:{q:summarize(entry,idx,tag,law,q) for q in ('primary','stale')} for law in ('R','B')}
    counts.update(sha256=sha256(path.read_bytes()).hexdigest(),assignments=len(y),
                  constructive_tracks=int((tag==1).sum()),separated_tracks=int((tag==-1).sum()),
                  unverified_tracks=int((tag==0).sum()),stats=stats)
    return counts


if __name__=='__main__':
    checks = audit()
    print({k:v for k,v in checks.items() if k!='stats'})
    print({law:{tag:row['fixed_helped'] for tag,row in by.items()} for law,by in checks['stats'].items()})
    (ROOT/'history.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8',newline='\n')
