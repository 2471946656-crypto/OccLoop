"""Separate measured packet assembly, label-free hypotheses and audit targets."""
import numpy as np
from b4514_evidence import measure
from b4514_grid import V, D, ERROR, N, TIMES, file, shards
from b4513_motion import screen, candidates, exit_mask, rotation
from b4513_profiles import profile_features
from b4512_lens import BITS

REMOVED = np.repeat(np.arange(1,4),8)
MEASURED = ('center','diff','info','polarity','width')


def concatenate(rows):
    return {k:np.concatenate([a[k] for a in rows]) for k in rows[0]}


def packets(part,law,arms=(0,1,2)):
    """Each row is a single acquisition. No shared predictor state across rows."""
    chunks = []
    for j in shards(part,law):
        with np.load(file(part,law,j)) as f:
            counts,index,pixels = (f[k] for k in ('counts','index','pixels'))
            n,a,m = counts.shape[:3]
            assert a==3 and n==N
            offsets = np.r_[0,np.cumsum(counts.sum((3,4)).ravel(),dtype=np.int64)].astype(int)
            # Bound RAM while sharing no statistics between groups or cameras.
            stride = a*m
            r = []
            for i in range(0,n,8):
                s = slice(offsets[i*stride],offsets[(i+8)*stride])
                h = np.repeat(f['hom'][i:i+8],stride,axis=0)
                r.append(measure(counts[i:i+8].reshape(-1,9,2),index[s],pixels[s],h))
            measured = concatenate(r)
            for k in ('seed','keep','width','polarity','envelope'):
                measured[k] = np.repeat(f[k],stride,axis=0)
            # These fields are evaluator targets. Do not pass them to decoding.
            for k in ('actual','rotation','target'):
                arr = f[k]
                measured[k] = np.repeat(arr[:,None],a,axis=1).reshape(n*stride,*arr.shape[2:])
            measured['arm'] = np.tile(np.repeat(np.arange(a),m),n)
            measured['world'] = np.tile(np.arange(m),n*a)
            measured['polarity'][measured['arm']==0] = 0
            which = np.isin(measured['arm'],arms)
            chunks.append({k:v[which] for k,v in measured.items()})
    return concatenate(chunks)


def blind(packed):
    return {k:packed[k] for k in MEASURED}


def references(data):
    """Use true positions *only* to label path comparisons and check exclusions."""
    x,y = data['center'],data['actual']
    delta = np.stack([x-y,x-y[:,:,::-1]],axis=2)
    square = np.square(delta).sum(-1)
    best = square.sum(3)
    dist = np.sqrt(square.max(3))
    entered,exited = best[:,[4,8]].argmin(2).T
    ties = (best[:,[4,8],0]==best[:,[4,8],1]).any(1)
    invalid = ~np.isfinite(x).all((1,2,3))|ties
    truth = entered^exited
    truth[invalid] = -1
    ref = []
    for skipped in (5,6,7):
        use = np.delete(np.arange(4,9),skipped-4)
        order = entered[:,None,None]^BITS[None]
        errs = dist[np.arange(len(x))[:,None,None],use[None,None,:],order]
        ref.append((errs.max(2)<=ERROR)&(dist[:,:4].min(2).max(1)[:,None]<=ERROR)&
                   (truth[:,None]==BITS[:,3]))
    ref = np.concatenate(ref,axis=1)
    fault = data['rotation']!=0
    omit = np.where(fault.any(1),fault.argmax(1)-4,0)
    intended = ref & ((omit[:,None]==0)|(omit[:,None]==REMOVED))
    err = np.where(fault,0.,dist.min(2)).max(1)
    failure = invalid|(err>ERROR)|(data['envelope'][:,0]>V)|(data['envelope'][:,1]<D)
    return dict(truth=truth,true_paths=ref,intended=intended,max_error=err,
                bad_input=failure|~intended.any(1),fault=omit)


def paths(raw):
    """Only observed centers enter the path screen, independent of light codes."""
    a = screen(raw)
    possible = candidates(a['cuts'],'clear')
    available = a['valid']&a['prefix']&a['unique']
    extra,scale = profile_features(raw,a['order'],a['cuts'])
    masks = exit_mask(possible,available)
    # Convert retained paths to sparse vectors before ranking.
    row,col = np.nonzero(possible)
    column = np.full((len(raw),24),-1,int)
    column[row,col] = np.arange(len(row))
    fields = np.column_stack([a['features'][row,col],extra[row,col]])
    axis = raw[:,:,1]-raw[:,:,0]
    local = np.empty((len(row),4))
    global_rate = np.empty(len(row))
    for skipped in (1,2,3):
        r = REMOVED[col]==skipped
        use = np.delete(np.arange(4,9),skipped)
        times = TIMES[use]
        z = axis[row[r]][:,use]*(1-2*BITS[col[r]%8,:,None])
        increments = rotation(z)
        speed = increments/np.diff(times)
        global_rate[r] = increments.sum(1)/2
        # Interpolate the skipped time from its two neighbors. Use the mean
        # of incident angular rates at a retained interior time.
        for k,t in enumerate(TIMES[5:]):
            l = np.searchsorted(times,t,'left')-1
            u = min(2,np.searchsorted(times,t,'right')-1)
            local[r,k] = .5*(speed[:,l]+speed[:,u])
    speed = candidates(a['cuts'],'speed')
    fallback_cost = (.5*(a['features'][:,:,0]+a['features'][:,:,2])+
                     .64*(a['features'][:,:,1]+a['features'][:,:,3]))
    f = np.where(speed,fallback_cost,np.inf).reshape(len(raw),12,2).min(1)
    fallback = np.where(speed.any(1),f.argmin(1),a['controls'][:,3])
    return dict(row=row,col=col,index=column,features=fields,local=local,net=global_rate,
                scale=scale[row],mask=masks,cuts=a['cuts'],fallback=fallback,
                trimmed=a['controls'][:,3],available=available)
