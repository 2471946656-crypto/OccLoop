"""Single held-out evaluation of the B45.15g turn-count evidence."""
import math
import numpy as np
from b4514_packets import references
from b4515_grid import N, SHARD, digest, npz, save
from b4515_score import safety
from b4515d_fit import mass
from b4515d_score import sign_test, RATES
from b4515g_bank import checked, verify, shard, ROOT, LAWS
from b4515g_policy import METHODS, ARMS, PARENTS

TESTS = [('L1','one_pair','pair'),('L1','one_local','local'),
         ('L1','one_pair','free_pair'),('L1','one_pair','post_pair'),
         ('JBS','one_pair','either_pair'),('JBS','one_local','either_local')]
TESTS += [('QL','one_pair',k) for k in ('pair','one_local','one_guard_dp','one_anchor',
                                       'one_peak','one_dp32','one_blind')]
TESTS += [('W','two_pair','one_pair'),('W','two_local','one_local'),('W','one_pair','pair')]


def upper(k,n):
    tail=.05/len(LAWS)
    if k==0:
        return -math.expm1(math.log(tail)/n)
    if k==n:
        return 1.
    lo,hi=0.,1.
    for _ in range(64):
        p=(lo+hi)*.5
        if sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))>tail:
            lo=p
        else:
            hi=p
    return (lo+hi)/2


def attach(d, grid, law):
    patterns = grid[law+'_patterns']
    chunks = []
    for j in range(N//SHARD):
        with np.load(shard(law, j)) as f:
            chunks.append({k: f[k] for k in ('seed','keep','slot','actual','rotation','envelope','target')})
    raw = {k: np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    for k in ('seed','keep','slot'):
        np.testing.assert_array_equal(raw[k], grid[law+'_'+k])
    n, m, h = d['address'].shape
    data = dict(center=d['center'].reshape(-1, 9, 2, 2), envelope=np.repeat(raw['envelope'], m*h, 0))
    for k in ('actual','rotation'):
        a = raw[k]
        data[k] = np.repeat(a[:, None], m, axis=1).reshape(-1, *a.shape[2:])
    targets = {k: a.reshape(n, m, h, *a.shape[1:]) for k,a in references(data).items()}
    addr = d['address']
    assert np.isin(addr, np.arange(4)).all()
    reply = (patterns[None, :, None] >> addr & 1).astype('i1')
    r, _, w = np.indices(addr.shape)
    physical = np.sign(raw['target'][r, w, addr+5]).astype('i1')
    table = d['policies']
    pred = np.where(reply[..., None, None] == 0, table, table[..., ::-1])
    if h == 2:
        assert np.all(reply + reply[:, ::-1, ::-1] == 1)
        assert np.all(targets['truth'] + targets['truth'][:, ::-1, ::-1] == 1)
        np.testing.assert_array_equal(pred, pred[:, ::-1, ::-1, :, ::-1])
    return dict(seed=raw['seed'], keep=raw['keep'], physical=physical, reply=reply, decisions=pred, **targets)


def check_safety(d, y, take):
    inputs = {k: d[k][take] for k in ('mask', 'cuts', 'available')}
    inputs.update({k: y[k][take] for k in ('truth','true_paths','bad_input','max_error')})
    choices = y['decisions'][take].reshape(*inputs['truth'].shape, -1)
    inputs['answers'] = choices
    record = safety(inputs)
    valid = (choices >= 0) & (choices <= 1)
    outside = (inputs['mask'][..., None] & (1 << choices.clip(0,1))) == 0
    record['outside'] = int((outside | ~valid).sum())
    record['upper'] = upper(record['lost_groups'], len(choices))
    record['passed'] = bool(record['passed'] and not record['outside'] and record['upper'] < .01)
    return record


def records(d,y,patterns):
    n,m,r = y['truth'].shape
    w=np.broadcast_to(mass(patterns,r)[None,:,None],(n,m,r)).copy()
    return dict(error=y['decisions']!=y['truth'][...,None,None], advice=d['replies'],
                truth=y['truth'], w=w, moving=d['moving'],safe=d['safe'], two=d['mask']==3)


def summarize(rows):
    values=[row['w'].ravel() for row in rows]
    w=np.concatenate(values)
    n=int(w.sum())
    out={}
    def flat(k):
        return np.concatenate([row[k].reshape(-1,*row[k].shape[3:]) for row in rows])
    wrong=flat('error')
    for j,k in enumerate(METHODS):
        h,i=map(int,w @ wrong[:,j])
        info=dict(honest=h,inverted=i,units20=19*h+i,
                  percent=[((100-q)*h+q*i)/n for q in RATES])
        if j < len(ARMS)*len(PARENTS):
            source=wrong[:,METHODS.index(PARENTS[j%len(PARENTS)])]
            info['fixed20']=int(w @ ((source & ~wrong[:,j]) @ [19,1]))
            info['harmed20']=int(w @ ((~source & wrong[:,j]) @ [19,1]))
        out[k]=info
    status={}
    for j,k in enumerate(ARMS):
        a=flat('advice')[:,j]
        issued=a>=0
        invalid=issued & (a!=flat('truth'))
        assert not (issued & ~flat('two')).any()
        status[k]=dict(issued=int(w@issued),incorrect=int(w@invalid))
    return dict(mass=n,methods=out,advice=status,safe=int(w@flat('safe')),
                moving=int(w@flat('moving')),two=int(w@flat('two')))


def subset(row,take):
    return {k:v[take] for k,v in row.items()}


def per_law(d,y,codes,data):
    groups={}
    counts=np.array([int(c).bit_count() for c in codes])
    for cohort, take in [('all',np.ones(len(y['keep']),bool)),('release',y['keep'])]:
        rows=subset(data,take)
        table={}
        for j in np.unique(counts):
            select=np.broadcast_to((counts==j).astype('i8')[None,:,None],rows['w'].shape)
            table[str(j)]=summarize([dict(rows,w=select)])
            if j==2:
                assert (rows['error'][:,counts==j].sum((1,2,4))==12).all()
        checks=check_safety(d,y,take)
        groups_with_bad_advice={}
        for j,name in enumerate(ARMS):
            a=rows['advice'][...,j]
            bad=(a>=0)&(a!=rows['truth'])
            k=int(bad.any((1,2)).sum())
            groups_with_bad_advice[name]=dict(groups=k,packets=int(bad.sum()),upper=upper(k,len(a)))
        support={}
        for i,name in enumerate(ARMS[:5]):
            viable=((d['angular'][take]>>i)&1)>0
            eligible=d['safe'][take]
            true=y['true_paths'][take]
            intentional=y['intended'][take]
            good=(viable&true).any(-1)
            missing=(~viable&true)&eligible[...,None]
            unavailable=eligible&~good
            support[name]=dict(safe=int(eligible.sum()),eligible_paths=int(true[eligible].sum()),
                               unsupported=int(missing.sum()),unsupported_intended=int((missing&intentional).sum()),
                               no_true_path=int(unavailable.sum()),no_true_groups=int(unavailable.any((1,2)).sum()),
                               both=int((viable[...,::2].any(-1)&viable[...,1::2].any(-1)).sum()),
                               neither=int((eligible&~viable.any(-1)).sum()))
        groups[cohort]=dict(safety=checks,flips=table,bad_advice=groups_with_bad_advice,support=support)
    return groups


def test(held,endpoint,method,base,idx):
    rng=np.random.default_rng([451574,idx])
    trials=np.zeros(20000,dtype='i8')
    all_d=[]
    fixed=harmed=denom=0
    for law in ('L' if endpoint=='L1' else endpoint):
        cache=held[law]
        e=cache['error']
        w=cache['w']
        if endpoint=='L1':
            e=e[:,1:]
            w=np.ones(e.shape[:3],dtype='i8')
        h=e[...,METHODS.index(base),:]
        z=e[...,METHODS.index(method),:]
        gain=(w*((h&~z)@[19,1])).sum((1,2))
        harm=(w*((z&~h)@[19,1])).sum((1,2))
        fixed+=int(gain.sum())
        harmed+=int(harm.sum())
        denom+=int(w.sum())
        delta=gain-harm
        all_d.extend(delta.tolist())
        v,c=np.unique(delta,return_counts=True)
        trials+=rng.multinomial(len(delta),c/len(delta),len(trials))@v
    s=sign_test(np.array(all_d))
    sig=int(s['tail'])*20*len(TESTS)<1<<(s['wins']+s['losses'])
    ci=np.percentile(5*trials/denom,[2.5,97.5])
    passed=bool(fixed>harmed and s['wins']>s['losses'] and sig and ci[0]>0)
    return dict(endpoint=endpoint,method=method,base=base,**s,fixed20=fixed,harmed20=harmed,
                mass=denom,gain_points=5*(fixed-harmed)/denom,ci_points=ci.tolist(),passed=passed)


def compare(law,k,table,method,base):
    m=table['methods']
    delta=m[method]['units20']-m[base]['units20']
    return dict(law=law,count=k,method=method,base=base,extra_points=5*delta/table['mass'],
                passed=bool(50*delta<=table['mass']))


def complete(by_law,full,held):
    pairs=[test(held,*spec,j) for j,spec in enumerate(TESTS)]
    relative=[]
    absolute=[]
    for law in LAWS:
        strata=by_law[law]['release']['flips']
        for k in range(3 if law in 'TQ' else 2):
            table=strata[str(k)]
            for parent in ('pair','local'):
                relative.append(compare(law,k,table,'one_'+parent,parent))
            if k in (0,2):
                absolute.append(compare(law,k,table,'one_pair','anchor' if k else 'ignore'))
    assert (len(pairs),len(relative),len(absolute))==(16,44,12)
    endpoints={}
    for keys in ('QL','JBS','TRUX','W'):
        for label,rows in [('release',held),('all',full)]:
            summary=summarize([rows[k] for k in keys])
            size=sum(len(rows[k]['w']) for k in keys)
            assert summary['mass']==72*size
            endpoints[keys+'_'+label]=dict(groups=size,**summary)
    for record in pairs:
        table=(by_law['L']['release']['flips']['1'] if record['endpoint']=='L1'
               else endpoints[record['endpoint']+'_release'])
        scores=table['methods']
        assert record['mass']==table['mass']
        assert (scores[record['base']]['units20']-scores[record['method']]['units20']
                ==record['fixed20']-record['harmed20'])
    def passes(idx):
        return all(pairs[k]['passed'] for k in idx)
    flags=dict(correction=passes([0,1,4,5]),time_structure=passes([2,3]),learned=passes(range(7,13)),
               stress=passes([13,14]),required=passes([*range(13),15]),
               relative=all(z['passed'] for z in relative),absolute=all(z['passed'] for z in absolute),
               correct_advice=all(not v['release']['bad_advice']['one']['groups'] for v in by_law.values()),
               retention=all(v['release']['safety']['passed'] for v in by_law.values()))
    promote=all(flags[k] for k in ('required','relative','absolute','correct_advice','retention'))
    return dict(endpoints=endpoints,contrasts=pairs,relative=relative,absolute=absolute,
                scores=by_law,flags=flags,replace=promote)


def main():
    if not __debug__ or (ROOT/'results.json').exists():
        raise RuntimeError('Score frozen predictions once with assertions enabled')
    grid=checked()
    bound=verify()
    by_law,full,held,hashes={},{},{},{}
    for name in LAWS:
        with np.load(ROOT/f'{name}_potential.npz') as f:
            d=dict(f)
        y=attach(d,grid,name)
        path=ROOT/f'{name}_labels.npz'
        npz(path,**y)
        hashes[path.name]=digest(path)
        assert (y['keep'].reshape(-1,20).sum(1)==18).all()
        patterns=grid[name+'_patterns']
        obs=records(d,y,patterns)
        by_law[name]=per_law(d,y,patterns,obs)
        full[name]=obs
        held[name]=subset(obs,y['keep'])
        del d,y
    result=complete(by_law,full,held)
    save(ROOT/'results.json',dict(bound=bound,labels=hashes,methods=METHODS,q_percent=RATES,**result))
    print(result['flags'],'Replace',result['replace'])
    print('Score',digest(ROOT/'results.json'))


if __name__=='__main__':
    main()
