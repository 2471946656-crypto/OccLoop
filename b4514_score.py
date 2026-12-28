"""Prespecified paired tests and false-exclusion audit for OccLoop B45.14."""
from decimal import Decimal, localcontext
import json
import math
import numpy as np
from b4514_grid import ROOT, ARMS, LAWS, file, shards, save, npz, digest
from b4514_packets import blind, packets, paths, references
from b4514_rank import METHODS, decisions
from b4514_evidence import MOMENTS

CONTRASTS = [('centered',0,'learned'),('classical',1,'classical_direction'),
             ('shared',1,'shared_direction'),('matched_time',2,'learned'),
             ('erase',1,'erased')]
EXTRA = [('old',1,'old_reversal'),('geometry',1,'selected_position'),
         ('analytic',1,'analytic'),('reverse',1,'reversed'),('skip',1,'skip_meter')]


def exact(d):
    """Rademacher sign randomization, with zeros removed and integer counts."""
    weights = [1]
    for k in np.abs(d).astype(int):
        if k:
            side = [0]*(2*int(k))
            weights = [a+b for a,b in zip(weights+side,side+weights)]
    center = len(weights)//2
    threshold = abs(int(sum(d)))
    tail = sum(a for j,a in enumerate(weights) if abs(j-center)>=threshold)
    n = int(np.count_nonzero(d))
    with localcontext() as ctx:
        ctx.prec = 18
        value = str(Decimal(tail)/Decimal(1<<n))
    return dict(p=value,tail=str(tail),nonzero_groups=n,below_one_percent=100*tail<(1<<n))


def paired(reference,learned,seed):
    """Use one difference count per independent carrier within each law."""
    change = reference.astype(int)-learned.astype(int)
    d = change.sum(-1)
    count = int(reference.size)
    rng = np.random.default_rng([451408,seed])
    samples = np.zeros(20000)
    for v in d:
        vals,n = np.unique(v,return_counts=True)
        samples += rng.multinomial(len(v),n/len(v),size=len(samples))@vals
    result = exact(d.ravel())
    return dict(n=count,groups=d.size,reference=int(reference.sum()),learned=int(learned.sum()),
                helped=int((change>0).sum()),harmed=int((change<0).sum()),net=int(d.sum()),
                better_groups=int((d>0).sum()),worse_groups=int((d<0).sum()),
                delta_points=100.*int(d.sum())/count,
                ci_points=np.percentile(100*samples/count,[2.5,97.5]).tolist(),
                passed=bool(d.sum()>0 and result['below_one_percent']),**result)


def upper(k,n):
    """Exact upper binomial inversion. Family error .05 across nine laws."""
    if not 0<=k<=n or n==0:
        raise ValueError('Invalid count')
    if k==n:
        return 1.
    if k==0:
        return -math.expm1(math.log(.05/9)/n)
    a,b = 0.,1.
    for _ in range(70):
        t = (a+b)/2
        cdf = sum(math.comb(n,i)*t**i*(1-t)**(n-i) for i in range(k+1))
        if cdf>.05/9:
            a = t
        else:
            b = t
    return b


def score(data,model,worlds):
    x = blind(data)
    p = paths(x['center'])
    answers,routes,direction = decisions(p,x,model)
    # Complete every prediction first. Only now attach evaluation fields.
    ref = references(data)
    keep = {k:data[k] for k in ('seed','keep','arm','world','center','diff','info','target')}
    keep.update({k:p[k] for k in ('cuts','mask','fallback','available')})
    keep.update(ref,answers=answers,routes=routes,reading=direction)
    return {k:a.reshape(-1,len(ARMS),worlds,*a.shape[1:]) for k,a in keep.items()}


def safety(d,idx):
    y,m = d['truth'][idx],d['mask'][idx]
    empty = m==0
    wrong = ((m==1)|(m==2))&(y>=0)&(m!=y+1)
    lost = empty|wrong
    count = int(lost.any((1,2)).sum())
    ref = d['true_paths'][idx]
    removed = ref & ((d['cuts'][idx]&3)!=0)
    problems = d['bad_input'][idx]|~d['available'][idx]
    bound = upper(count,len(y))
    return dict(groups=len(y),n=y.size,correct=int(((m==y+1)&(y>=0)).sum()),
                ambiguous=int((m==3).sum()),wrong=int(wrong.sum()),empty=int(empty.sum()),
                missing=int((m==4).sum()),invalid=int(problems.sum()),
                maximum_error=float(np.nanmax(d['max_error'][idx])),
                false_exclusions=int(lost.sum()),lost_groups=count,upper=bound,
                reference_paths=int(ref.sum()),lost_paths=int(removed.sum()),
                by_arm_lost=lost.sum((0,2)).tolist(),
                passed=not (count or problems.any() or removed.any() or bound>=.01))


def tables(d,idx):
    a = d['answers'][idx]
    y = d['truth'][idx]
    bad = (a!=y[:,:,:,None])|(y[:,:,:,None]<0)
    # A directional probe is descriptive. Exclude near-stops only from that probe.
    target = d['target'][idx,:,:,5:]
    informative = abs(target)>=.25
    signal = d['reading'][idx,:,:,5:,:]
    result = {}
    for i,arm in enumerate(ARMS):
        m = d['mask'][idx,i]
        z = bad[:,i]
        hit = np.sign(signal[:,i])*np.sign(target[:,i,:,:,None])
        active = informative[:,i]
        probe = (.5*(1.+hit[active])).mean(0)
        entry = dict(n=int(z.shape[0]*z.shape[1]),masks=np.bincount(m.ravel(),minlength=5).tolist(),
                     direction=dict(eligible=int(active.sum()),sign_credit=probe.tolist()),methods={})
        for j,name in enumerate(METHODS):
            entry['methods'][name] = dict(errors=int(z[:,:,j].sum()),
                  affected=int(z[:,:,j].any(1).sum()),missing=int((a[:,i,:,j]<0).sum()),
                  wrong_when_ambiguous=int((z[:,:,j]&(m==3)).sum()))
        result[arm] = entry
    return dict(safety=safety(d,idx),arms=result),bad


def compare(errors):
    out = {}
    for i,group in enumerate(('TQ','T','Q','RBUX','SJ','L')):
        block = np.stack([errors[law] for law in group])
        primary = block[:,:,1,:,METHODS.index('learned')]
        out[group] = {}
        for j,(name,arm,method) in enumerate(CONTRASTS+EXTRA):
            reference = block[:,:,arm,:,METHODS.index(method)]
            out[group][name] = paired(reference,primary,100*i+j)
    return out


def pixel_check(law):
    """Compare archived images within carriers. Expand only one frame batch at a time."""
    from b4514_grid import unpack
    pairs = dict(flat=[0,0],ramp=[0,0],offset=[0,0],ramp_vs_offset=[0,0])
    for j in shards('test',law):
        with np.load(file('test',law,j)) as f:
            counts = f['counts']
            ids,px = f['index'],f['pixels']
        offset = 0
        for c in counts:
            end = offset+int(c.sum())
            a = unpack(dict(counts=c,index=ids[offset:end],pixels=px[offset:end]))
            offset = end
            for k,arm in enumerate(ARMS):
                diff = int(np.count_nonzero(a[k,0]!=a[k,1]))
                pairs[arm][0] += int(diff>0)
                pairs[arm][1] += diff
            diff = int(np.count_nonzero(a[1]!=a[2]))
            pairs['ramp_vs_offset'][0] += int(diff>0)
            pairs['ramp_vs_offset'][1] += diff
    return pairs


def main():
    model = json.loads((ROOT/'model.json').read_text(encoding='utf-8'))
    for name,h in model['sha256'].items():
        if digest(ROOT/name)!=h:
            raise ValueError('Development data changed',name)
    result,errors,pixels = {},{},{}
    for law in LAWS:
        sample = packets('test',law)
        data = score(sample,model,2 if law in 'TQ' else 1)
        npz(ROOT/f'{law}.npz',**data)
        idx = data['keep'][:,0,0]
        assert np.all(data['keep']==idx[:,None,None]) and (idx.reshape(-1,20).sum(1)==18).all()
        if law in 'TQ':
            pixels[law] = pixel_check(law)
            np.testing.assert_array_equal(data['answers'][:,0,0],data['answers'][:,0,1])
            assert pixels[law]['flat']==[0,0]
        release,errors[law] = tables(data,idx)
        all_rows,_ = tables(data,np.ones_like(idx))
        result[law] = dict(release=release,all=all_rows)
        print(law,'ramp',errors[law][:,1].sum((0,1)).tolist(),
              'safety',release['safety']['passed'],flush=True)
        del data,sample
    tests = compare(errors)
    passes = {k:item['passed'] for k,item in tests['TQ'].items() if k in [c[0] for c in CONTRASTS]}
    passes['both_dp'] = passes['classical'] and passes['shared']
    passes['ordinary'] = min(tests['RBUX'][k]['delta_points'] for k in ('classical','shared'))>=-.1
    passes['safety'] = all(u['release']['safety']['passed'] for u in result.values())
    save(ROOT/'results.json',dict(model=digest(ROOT/'model.json'),methods=METHODS,routes=METHODS[1:],
            meters=(*MOMENTS,'learned'),arms=ARMS,scores=result,pixels=pixels,
            contrasts=CONTRASTS,paired=tests,gates=passes))
    print(passes,flush=True)


if __name__=='__main__':
    main()
