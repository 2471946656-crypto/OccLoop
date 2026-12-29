"""Score the B45.15h locked inputs and conditional decisions once."""
import math
import numpy as np
from b4514_packets import references
from b4515_grid import npz,save
from b4515_score import safety
from b4515d_score import sign_test
from b4515h_bank import checked,verify,METHODS
from b4515h_spec import (ROOT,CONTROLLERS,LAWS,SHARD,N,SELECT,CLOCKS,Q,digest,shard)

TESTS=[('learned','local',name,'local') for name in CONTROLLERS[1:-1]]
TESTS+=[('learned','pair',name,'pair') for name in CLOCKS]
TESTS+=[('learned','pair','learned',m) for m in ('local','guard_dp','peak','anchor','dp32')]


def upper(k,n):
    if not k:
        return -math.expm1(math.log(.05/9)/n)
    if k==n:
        return 1.
    lo,hi=0.,1.
    for _ in range(64):
        m=(lo+hi)/2
        c=sum(math.comb(n,j)*m**j*(1-m)**(n-j) for j in range(k+1))
        if c>.05/9:
            lo=m
        else:
            hi=m
    return (lo+hi)/2


def image_rows(raw):
    counts=raw['counts']
    n,w,t,c=counts.shape
    rows=np.zeros((counts.size,19200),dtype='u1')
    rows[np.repeat(np.arange(counts.size),counts.ravel()),raw['index']]=raw['pixels']
    return rows.reshape(n,w,t,c,19200)


def labels(k,d,g):
    truth=[]
    for j in range(N//SHARD):
        sl=slice(j*SHARD,(j+1)*SHARD)
        with np.load(shard(k,j)) as f:
            raw=dict(f)
        for key in ('seed','keep'):
            np.testing.assert_array_equal(g[key][sl],raw[key])
        pixels=image_rows(raw)
        gap=(pixels[:,0]!=pixels[:,1]).sum((-1,-2))
        if k=='Z':
            with np.load(shard('E',j)) as f:
                original=image_rows(f)
                np.testing.assert_array_equal(original[:,:,:5],pixels[:,:,:5])
                for key in ('hom','seed','parameters'):
                    np.testing.assert_array_equal(f[key],raw[key])
                for key in ('polarity','width'):
                    np.testing.assert_array_equal(f[key][:,:5],raw[key][:,:5])
            del original
        del pixels
        def arranged(field):
            x=raw[field].swapaxes(1,2)[:,SELECT].swapaxes(2,3)
            return x.reshape(-1,*x.shape[3:])
        data=dict(actual=arranged('actual'),rotation=arranged('rotation'),
                  center=d['center'][sl].reshape(-1,9,2,2),envelope=np.repeat(raw['envelope'],6,axis=0))
        y=references(data)
        values={key:v.reshape(SHARD,3,2,*v.shape[1:]) for key,v in y.items()}
        values['different_pixels']=gap
        values['target']=arranged('target').reshape(SHARD,3,2,9)
        truth.append(values)
    return {key:np.concatenate([row[key] for row in truth]) for key in truth[0]}


def check(d,y,take,j):
    block={k:d[k][take,j:j+1] for k in ('mask','cuts','available')}
    block.update({k:y[k][take,j:j+1] for k in ('truth','true_paths','bad_input','max_error')})
    a=d['policies'][take,j:j+1].reshape(*block['truth'].shape,-1)
    block['answers']=a
    record=safety(block)
    outside=(block['mask'][...,None] & (1<<a.clip(0,1)))==0
    record['outside']=int((outside|(a<0)|(a>1)).sum())
    record['upper']=upper(record['lost_groups'],record['groups'])
    record['passed']=bool(record['passed'] and not record['outside'] and record['upper']<.01)
    return record


def choose(d,arm):
    # Append the construction-aware choice only here, after predictions are locked.
    c=d['choices']
    v=np.concatenate([c,np.full((*c.shape[:2],1),arm,dtype='i1')],axis=-1)
    assert np.array_equal(v[:,0],v[:,1])
    r,w=np.indices(c.shape[:2])
    choice=d['policies'][r[:,:,None],v,w[:,:,None]]
    return v[:,0],choice.swapaxes(1,2)


def assess(d,y,arm,g):
    out={}
    selected,pred=choose(d,arm)
    assert (y['truth']==y['truth'][:,:1]).all()
    err=pred!=y['truth'][:,:1,:,None,None]
    counts=err.sum(2).astype('i1')
    for part,take in [('all',np.ones(N,bool)),('release',g['keep'])]:
        clocks={}
        for j,name in enumerate(CLOCKS):
            pix=y['different_pixels'][take][:,SELECT[j]].sum(1)
            answers=d['policies'][take,j]
            mistakes=answers!=y['truth'][take,j,:,None,None]
            rates=y['target'][take,j]
            clocks[name]=dict(identical=int((pix==0).sum()),min_different=int(pix.min()),
                              max_different=int(pix.max()),opposite=int((y['truth'][take,j].sum(1)==1).sum()),
                              ideal_rate_gap=float(abs(rates[:,0]-rates[:,1]).max()),
                              identical_tables=int((answers[:,0]==answers[:,1]).all((1,2)).sum()),
                              exactly_one=int((mistakes.sum(1)==1).all((1,2)).sum()),
                              safety=check(d,y,take,j))
        pick=selected[take]
        out[part]=dict(clocks=clocks,hits=(pick==arm).sum(0).tolist(),early=(pick==1).sum(0).tolist())
    return out,selected,counts


def summary(counts,part,keys):
    totals=sum(counts[k][part].astype('i8') for k in keys)
    n=2*len(keys)*int(part.sum())
    assert totals.shape[1:]==(len(CONTROLLERS),len(METHODS),2)
    return dict(packets=n,errors=totals.sum(0).tolist(),min_per_group=totals.min(0).tolist())


def pair_test(counts,keep,j):
    c,m,b,n=TESTS[j]
    def error(a,v):
        return sum(counts[k][keep,CONTROLLERS.index(a),METHODS.index(v),0].astype(int) for k in 'ED')
    delta=error(b,n)-error(c,m)
    rng=np.random.default_rng([451584,j])
    values,freq=np.unique(delta,return_counts=True)
    replicates=rng.multinomial(len(delta),freq/len(delta),size=20000)@values
    points=25*replicates/len(delta)
    ci=np.percentile(points,[2.5,97.5])
    s=sign_test(delta)
    succeeds=int(s['tail'])*20*len(TESTS)<(1<<(s['wins']+s['losses']))
    passed=bool(delta.sum()>0 and s['wins']>s['losses'] and succeeds and ci[0]>0)
    return dict(candidate=[c,m],base=[b,n],gain_points=float(delta.mean()*25),
                ci_points=ci.tolist(),**s,passed=passed)


def complete(data,chooses,counts,keep):
    np.testing.assert_array_equal(chooses['E'][:,:-1],chooses['Z'][:,:-1])
    pairs=[pair_test(counts,keep,j) for j in range(len(TESTS))]
    assert len(pairs)==21
    scores={}
    for part,take in [('all',np.ones(N,bool)),('release',keep)]:
        scores[part]={keys:summary(counts,take,keys) for keys in ['E','D','Z','ED','EZ']}
    def passed(i,j):
        return all(a['passed'] for a in pairs[i:j])
    flags=dict(local_timing=passed(0,3),classical_timing=passed(3,13),
               pair_timing=passed(13,16),learned_decoder=passed(16,21))
    flags.update(optical=True,ambiguity=True,retention=True,
                 no_cue_floor=bool((np.asarray(scores['all']['EZ']['min_per_group'])[:-1]>=1).all()))
    for law in LAWS:
        for j,clock in enumerate(CLOCKS):
            h=data[law]['all']['clocks'][clock]
            if j==(1 if law=='E' else 2):
                flags['optical'] &= h['min_different']>0
            else:
                flags['ambiguity'] &= (h['identical']==h['opposite']==h['identical_tables']==h['exactly_one']==N
                                       and h['ideal_rate_gap']<1.e-10)
            flags['retention'] &= data[law]['release']['clocks'][clock]['safety']['passed']
    return dict(conditions=data,scores=scores,tests=pairs,flags=flags)


def main():
    if not __debug__ or (ROOT/'results.json').exists():
        raise RuntimeError('Evaluate the locked camera bank once')
    g=checked()
    bound=verify()
    data,chooses,counts,hashes={},{},{},{}
    for k in LAWS:
        with np.load(ROOT/(k+'_potential.npz')) as f:
            d=dict(f)
        y=labels(k,d,g)
        path=ROOT/(k+'_labels.npz')
        npz(path,**y)
        hashes[path.name]=digest(path)
        data[k],chooses[k],counts[k]=assess(d,y,1 if k=='E' else 2,g)
    result=complete(data,chooses,counts,g['keep'])
    save(ROOT/'results.json',dict(bound=bound,labels=hashes,methods=METHODS,controllers=CONTROLLERS,
                                  q_percent=Q,**result))
    print(result['flags'])
    print(digest(ROOT/'results.json'))


if __name__=='__main__':
    main()
