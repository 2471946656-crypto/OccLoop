"""Anonymous point sets with only a speed cap. Offline and selected-frame APIs are separate."""
from functools import lru_cache
from itertools import permutations
import numpy as np

TOL = 1.e-10


@lru_cache(maxsize=5)
def permutations_of(n):
    if not 2<=n<=5:
        raise ValueError('exhaustive reference implementation supports 2 to 5 objects')
    return np.array(list(permutations(range(n))))


def edges(x,y,dt,include_displacement=True):
    """Each row is a pair of unordered sets. dt has one duration per row."""
    p = permutations_of(x.shape[1])
    d = np.square(x[:,:,None]-y[:,None,:]).sum(3)
    a = d[:,np.arange(x.shape[1]),p]
    speeds = np.sqrt(a.max(2))/dt[:,None]
    rank = np.partition(speeds,1,axis=1)
    # Keep B45.3's coordinate reduction order for near-tied sums on rounded tracks.
    displacement = (p[np.square(x[:,None]-y[:,p]).sum((2,3)).argmin(1)]
                    if include_displacement else None)
    return rank[:,0],rank[:,1],p[speeds.argmin(1)],displacement


def join(sequence):
    """Ordered forward maps to exit-to-entry permutation."""
    current = np.broadcast_to(np.arange(sequence.shape[2]),(len(sequence),sequence.shape[2]))
    for step in sequence.transpose(1,0,2):
        current = np.take_along_axis(step,current,axis=1)
    return current.argsort(1)


def selected(positions,times):
    """Only actual observations. No dense trajectory, true speed or correspondence."""
    x = np.asarray(positions,dtype=float)
    t = np.asarray(times,dtype=float)
    if (x.ndim!=4 or len(t)!=x.shape[1] or len(t)<2 or not np.isfinite(x).all()
            or not np.isfinite(t).all() or not (np.diff(t)>0).all()):
        raise ValueError('require finite sets [batch, observations, targets, dimensions] in time order')
    n,q = x.shape[2:]
    left = x[:,:-1].reshape(-1,n,q)
    right = x[:,1:].reshape(-1,n,q)
    f,s,b,d = edges(left,right,np.tile(np.diff(t),len(x)))
    return dict(lower=f.reshape(len(x),-1).max(1),upper=s.reshape(len(x),-1).min(1),
                assignment=join(b.reshape(len(x),-1,n)),displacement=join(d.reshape(len(x),-1,n)))


def classify(record,cap):
    """1 for a unique assignment, 0 for ambiguity and -1 for no feasible explanation."""
    return np.where(record['lower']>cap+TOL,-1,np.where(record['upper']>cap+TOL,1,0))


def grid(x):
    """Offline. All pairwise thresholds for a batch of densely recorded unit-time series."""
    n,t = x.shape[:2]
    lo,hi = [np.zeros((n,t,t)) for _ in range(2)]
    i,j = np.triu_indices(t,1)
    a,b,_,_ = edges(x[:,i].reshape(-1,*x.shape[2:]),x[:,j].reshape(-1,*x.shape[2:]),
                    np.tile(j-i,n),include_displacement=False)
    lo[:,i,j] = a.reshape(n,-1)
    hi[:,i,j] = b.reshape(n,-1)
    return lo,hi


def dense_minimum(lo):
    return np.diagonal(lo,1,axis1=1,axis2=2).max(1)


def feasible_graph(lo,hi,cap):
    v = np.broadcast_to(np.asarray(cap,dtype=float),len(lo))
    if (not np.isfinite(v).all()) or (v+TOL<dense_minimum(lo)).any():
        raise ValueError('cap does not admit a dense path')
    return (hi>v[:,None,None]+TOL)&(lo<=v[:,None,None]+TOL)


def shortest(graph):
    """Reference shortest path. Return interior exposure count, −1 if none."""
    n,t = graph.shape[:2]
    hops = np.full((n,t),t+1)
    hops[:,0] = 0
    for j in range(1,t):
        hops[:,j] = 1+np.where(graph[:,:j,j],hops[:,:j],t+1).min(1)
    return np.where(hops[:,-1]<t,hops[:,-1]-1,-1)


def farthest(graph):
    """Correct under the dense path premise, not a generic graph algorithm."""
    n,t = graph.shape[:2]
    cur = np.zeros(n,dtype=int)
    ans = np.full(n,-1)
    active = np.ones(n,bool)
    for k in range(t-1):
        best = np.where(graph[np.arange(n),cur],np.arange(t),-1).max(1)
        active &= best>cur
        ans[active&(best==t-1)] = k
        active &= best<t-1
        cur[active] = best[active]
        if not active.any():
            break
    return ans


def widest_two(hi):
    """Best upper endpoint for at most two interior observations, no labels or cap input."""
    i,j = np.triu_indices(hi.shape[1]-2,1)
    i,j = i+1,j+1
    direct = hi[:,0,-1]
    single = np.minimum(hi[:,0,1:-1],hi[:,1:-1,-1]).max(1)
    pairs = np.minimum(np.minimum(hi[:,0,i],hi[:,i,j]),hi[:,j,-1]).max(1)
    return np.maximum(np.maximum(direct,single),pairs)


def safe_next(points,cap,t,stop):
    """Causal step. Give the last observed set and a known valid speed bound only."""
    n = len(points)
    i,j = np.triu_indices(n,1)
    separation = np.linalg.norm(points[i]-points[j],axis=-1).min()
    if (not np.isfinite(cap)) or cap<0 or t>=stop:
        raise ValueError('invalid cap or time')
    step = stop-t
    while step>0 and not (2*(cap+TOL)*step<separation):
        step -= 1
    return t+step if step else None


def causal_counts(x,cap):
    """Vectorized replay of safe_next on archived sets, using only the visited times."""
    n,t,m = x.shape[:3]
    i,j = np.triu_indices(m,1)
    cur = np.zeros(n,dtype=int)
    ans = np.full(n,-1)
    active = np.ones(n,bool)
    v = np.broadcast_to(np.asarray(cap,dtype=float),n)
    for k in range(t-1):
        a = x[np.arange(n),cur]
        sep = np.linalg.norm(a[:,i]-a[:,j],axis=2).min(1)
        hop = np.ceil(sep/(2*(v+TOL))).astype('int64')-1
        active &= hop>0
        cur[active] = np.minimum(t-1,cur[active]+hop[active])
        ans[active&(cur==t-1)] = k
        active &= cur<t-1
        if not active.any():
            break
    return ans


def _timeseries(positions,times,cap,error):
    x = np.asarray(positions,dtype=float)
    t = np.asarray(times,dtype=float)
    if (x.ndim!=3 or x.shape[2]<1 or t.ndim!=1 or len(x)!=len(t) or len(x)<2
            or not np.isfinite(x).all() or not np.isfinite(t).all() or (np.diff(t)<=0).any()):
        raise ValueError('finite [observations,targets,coordinates], strictly increasing times required')
    if not np.isfinite([cap,error]).all() or min(cap,error)<0:
        raise ValueError('speed and position error must be finite and nonnegative')
    permutations_of(x.shape[1])
    return x,t


def check(positions,times,cap,error=0.):
    """Selected frames only. No knowledge of the hidden interval.

    The output is conditional on the speed cap, a bijective observation at each time
    and the stated localization error. Positive error gives a necessary edge filter.
    """
    x,t = _timeseries(positions,times,cap,error)
    gap = np.diff(t)
    a,b,perms,_ = edges(x[:-1],x[1:],gap,include_displacement=False)
    # Work in speed units so a common tolerance is conservative for the upper endpoint.
    low = max(0.,float((a-2*error/gap).max()))
    high = float((b-2*error/gap).min())
    status = 'infeasible' if cap+TOL<low else ('unique' if cap+TOL<high else 'ambiguous')
    return dict(status=status,lower=low,upper_exclusive=high,interiors=len(x)-2,
                exit_to_entry=join(perms[None])[0].tolist() if status=='unique' else None)


def minimum(positions,times,cap):
    """Offline only. Return a minimum subsequence or witnesses. The input must be exact.

    A dense feasibility pass precedes a single forward scan. No interval is tested
    twice beyond the prepass and at most two new tests per input frame are needed.
    """
    x,t = _timeseries(positions,times,cap,0.)
    n = len(x)
    adj,other,p,_ = edges(x[:-1],x[1:],np.diff(t),include_displacement=False)
    base = dict(dense_lower=float(adj.max()),interval_tests=n-1)
    if (adj>cap+TOL).any():
        return dict(base,status='infeasible',edge=int(np.argmax(adj)),interiors=None)
    if (other<=cap+TOL).any():
        k = int(np.flatnonzero(other<=cap+TOL)[0])
        valid = permutations_of(x.shape[1])
        worst = np.linalg.norm(x[k,None]-x[k+1,valid],axis=2).max(1)/(t[k+1]-t[k])
        alternatives = valid[worst<=cap+TOL]
        order = np.repeat(p[None],2,axis=0)
        order[:,k] = alternatives[:2]
        witness = join(order)
        assert not np.array_equal(*witness)
        return dict(base,status='ambiguous_even_dense',edge=k,interiors=None,
                    alternatives=alternatives[:2].tolist(),exit_witnesses=witness.tolist())
    route = [0]
    best = 1
    for j in range(2,n):
        i = route[-1]
        _,high,_,_ = edges(x[i:i+1],x[j:j+1],np.array([t[j]-t[i]]),include_displacement=False)
        base['interval_tests'] += 1
        if high[0]<=cap+TOL:
            route.append(best)
        best = j
    route.append(best)
    assert len(route)==len(set(route))
    recovered = check(x[route],t[route],cap)
    assert recovered['status']=='unique'
    return dict(base,status='unique',interiors=len(route)-2,indices=route,
                times=t[route].tolist(),exit_to_entry=recovered['exit_to_entry'])


def main():
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description='Anonymous identity audit for 2 to 5 points')
    parser.add_argument('mode',choices=('check','plan'))
    parser.add_argument('input',type=Path,help='JSON with positions, times and cap, optional error')
    a = parser.parse_args()
    data = json.loads(a.input.read_text(encoding='utf8'))
    err = float(data.get('error',0.))
    args = (data['positions'],data['times'],float(data['cap']))
    if a.mode=='plan' and err!=0:
        parser.error('a minimum offline schedule requires exact positions')
    result = check(*args,err) if a.mode=='check' else minimum(*args)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
