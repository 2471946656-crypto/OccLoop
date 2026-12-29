"""B45.15i one locked score, paired tests and independent group safeguards."""
import json
import math
import numpy as np
from b4514_packets import references
from b4515_grid import npz
from b4515_score import safety
from b4515d_score import sign_test
from b4515h_score import image_rows
from b4515i_bank import checked, verify, METHODS
from b4515i_spec import (ROOT, CONTROLLERS, LAWS, SHARD, N, SELECT, CLOCKS, Q,
                         digest, bank, useful, TESTS, POPS)


def upper(k,n):
    if not k:
        return -math.expm1(math.log(.05/18)/n)
    if k==n:
        return 1.
    lo,hi=0.,1.
    for _ in range(64):
        m=(lo+hi)/2
        c=sum(math.comb(n,j)*m**j*(1-m)**(n-j) for j in range(k+1))
        if c>.05/18:
            lo=m
        else:
            hi=m
    return (lo+hi)/2


def labels(k,d,g):
    truth=[]
    for j in range(N//SHARD):
        sl=slice(j*SHARD,(j+1)*SHARD)
        with np.load(bank(k,j)) as f:
            raw=dict(f)
        for key in ('seed','keep'):
            np.testing.assert_array_equal(g[key][sl],raw[key])
        pixels=image_rows(raw)
        gap=(pixels[:,0]!=pixels[:,1]).sum((-1,-2))
        np.testing.assert_array_equal(pixels[:,0,:5],pixels[:,1,:5])
        if k in ('Z','F','FT'):
            with np.load(bank({'Z':'E','F':'D','FT':'DT'}[k],j)) as f:
                original=image_rows(f)
                prefix=5 if k=='Z' else 4
                np.testing.assert_array_equal(original[:,:,:prefix],pixels[:,:,:prefix])
                np.testing.assert_allclose(f['actual'][:,:,:5],raw['actual'][:,:,:5],atol=1.e-14,rtol=0)
                if k=='Z':
                    np.testing.assert_array_equal(f['flat'],raw['flat'])
                else:
                    # Same centers at all five time stamps, entry integration differs.
                    values_entry=(original[:,0,4]!=pixels[:,0,4]).sum((1,2))
                    assert (values_entry>0).all()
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
        if k in ('F','FT'):
            values['entry_changed']=values_entry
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
    choice=np.column_stack([d['choices'],np.full(len(d['choices']),arm,dtype='i1')])
    answers=d['policies'][np.arange(len(choice))[:,None],choice]
    return choice,answers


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
        out[part]=dict(clocks=clocks,hits=(pick==arm).sum(0).tolist(),early=(pick==1).sum(0).tolist(),
                       flat=(d['symmetric'][take]==arm).sum(0).tolist(),
                       reversed=(d['inverted'][take]==arm).sum(0).tolist())
        if 'entry_changed' in y:
            changes=y['entry_changed'][take]
            out[part]['entry_pixels']=[int(changes.min()),int(changes.max())]
    return out,selected,counts


def summary(counts,part,keys):
    totals=sum(counts[k][part] for k in keys)
    n=2*len(keys)*int(part.sum())
    assert totals.shape[1:]==(len(CONTROLLERS),len(METHODS),2)
    return dict(packets=n,errors=totals.sum(0).tolist(),min_per_group=totals.min(0).tolist())


def compare(delta,units,j):
    assert len(delta)>0 and (abs(delta)<=units).all()
    rng=np.random.default_rng([451594,j])
    values,freq=np.unique(delta,return_counts=True)
    replicates=rng.multinomial(len(delta),freq/len(delta),size=20000)@values
    points=(100/units)*replicates/len(delta)
    ci=np.percentile(points,[2.5,97.5])
    s=sign_test(delta)
    exact=int(s['tail'])*20*len(TESTS)<(1<<(s['wins']+s['losses']))
    better=bool(delta.sum()>0 and s['wins']>s['losses'] and exact and ci[0]>0)
    harm=bool(delta.sum()<0 and s['wins']<s['losses'] and exact and ci[1]<0)
    return dict(gain_points=float(delta.mean()*(100/units)),ci_points=ci.tolist(),**s,
                passed=better,worse=harm)


def pair_test(counts,choices,keep,j):
    pop,c,m,b,n=TESTS[j]
    def error(a,v):
        i=CONTROLLERS.index(a)
        def condition(k):
            if v in ('ramp','flat'):
                selected=choices[k][int(v=='flat')][:,i]
                return (selected!=useful(k)).astype(int)
            return counts[k][:,i,METHODS.index(v),0].astype(int)
        return sum(condition(k) for k in POPS[pop])[keep]
    x,y=error(c,m),error(b,n)
    units=2 if m=='ramp' else 4
    return dict(cohort=pop,candidate=[c,m],base=[b,n],n=int(len(x)*units),errors=[int(x.sum()),int(y.sum())],
                **compare(y-x,units,j))


def complete(data,choices,counts,keep):
    np.testing.assert_array_equal(choices['E'][0][:,:-1],choices['Z'][0][:,:-1])
    np.testing.assert_array_equal(choices['E'][1],choices['Z'][1])
    pairs=[pair_test(counts,choices,keep,j) for j in range(len(TESTS))]
    assert len(pairs)==24
    scores={}
    for name,take in [('all',np.ones(N,bool)),('release',keep)]:
        scores[name]={k:summary(counts,take,keys) for k,keys in POPS.items()}
    def passed(i,j):
        return all(a['passed'] for a in pairs[i:j])
    flags=dict(old=passed(0,1),calibrated=passed(1,2),scheduling=passed(2,8),
               pairing=passed(8,11),over_abs_fit=passed(11,14),decoding=passed(14,17),
               position=passed(17,19),temporal=passed(19,21),combined=passed(21,24))
    flags.update(optical=True,ambiguity=True,retention=True,
                 no_cue_floor=bool((np.asarray(scores['all']['EZ']['min_per_group'])[:-1]>=1).all()))
    for law in LAWS:
        for j,clock in enumerate(CLOCKS):
            s=data[law]['all']['clocks'][clock]
            if j==useful(law):
                flags['optical'] &= s['min_different']>0
            else:
                flags['ambiguity'] &= (s['identical']==s['opposite']==s['identical_tables']==s['exactly_one']==N
                                        and s['ideal_rate_gap']<1.e-10)
            flags['retention'] &= data[law]['release']['clocks'][clock]['safety']['passed']
    return dict(conditions=data,scores=scores,tests=pairs,flags=flags)


def main():
    path=ROOT/'results.json'
    if not __debug__ or path.exists():
        raise RuntimeError('Score each locked bank only once')
    g=checked()
    bound=verify()
    data,choices,counts,hashes={},{},{},{}
    for k in LAWS:
        with np.load(ROOT/(k+'_potential.npz')) as f:
            d=dict(f)
        y=labels(k,d,g)
        label=ROOT/(k+'_labels.npz')
        npz(label,**y)
        hashes[label.name]=digest(label)
        data[k],selected,counts[k]=assess(d,y,useful(k),g)
        choices[k]=(selected,d['symmetric'])
        del d,y
    result=complete(data,choices,counts,g['keep'])
    record=dict(bound=bound,labels=hashes,methods=METHODS,controllers=CONTROLLERS,q_percent=Q,**result)
    content=json.dumps(record,allow_nan=False,separators=(',',':'))+'\n'
    tmp=ROOT/'results.part.json'
    tmp.write_bytes(content.encode())
    tmp.replace(path)
    print(result['flags'])
    print(digest(path))


if __name__=='__main__':
    main()
