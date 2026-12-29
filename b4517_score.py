"""B45.17 one locked score after publication of all camera-side decisions."""
import json,math
import numpy as np
from b4514_packets import references
from b4515_grid import npz
from b4515_score import safety
from b4515d_score import sign_test
from b4515h_score import image_rows
from b4517_bank import camera,checked,verify
from b4517_spec import (ROOT,CHOICES,STATES,CONDITIONS,SHARD,N,SELECT,CLOCKS,Q,DP,ROUTE,WHOLE,MAIN,CLASSIC,TARGET,FLAT,
                         digest,bank,potential,label,useful,TESTS,PAIRS,PHYSICAL,METHODS,TYPES)


def upper(k,n):
    if not k:
        return -math.expm1(math.log(.05/PHYSICAL)/n)
    if k==n:
        return 1.
    lo,hi=0.,1.
    for _ in range(64):
        m=(lo+hi)/2
        c=sum(math.comb(n,j)*m**j*(1-m)**(n-j) for j in range(k+1))
        if c>.05/PHYSICAL:
            lo=m
        else:
            hi=m
    return (lo+hi)/2


def labels(k,field,state,arm,d,g):
    truth=[]
    for j in range(N//SHARD):
        sl=slice(j*SHARD,(j+1)*SHARD)
        with np.load(bank(k,j)) as f:
            raw=dict(f)
        for key in ('seed','keep','beta'):
            np.testing.assert_array_equal(g[key][sl],raw[key])
        pixels=image_rows(camera(raw,state,field,arm))
        gap=(pixels[:,0]!=pixels[:,1]).sum((-1,-2))
        np.testing.assert_array_equal(pixels[:,0,:5],pixels[:,1,:5])
        if k in ('F','FT'):
            with np.load(bank({'F':'D','FT':'DT'}[k],j)) as f:
                original=image_rows(camera(f,state,field,arm))
                prefix=4
                np.testing.assert_array_equal(original[:,:,:prefix],pixels[:,:,:prefix])
                np.testing.assert_allclose(f['actual'][:,:,:5],raw['actual'][:,:,:5],atol=1.e-14,rtol=0)
                values_entry=(original[:,0,4]!=pixels[:,0,4]).sum((1,2))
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


def assess(d,y,arm,g):
    out={}
    selected=np.column_stack([d['choices'],np.full(N,arm,'i1')])
    pred=d['policies'][np.arange(len(selected))[:,None],selected]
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
        out[part]=dict(clocks=clocks,hits=(selected[take]==arm).sum(0).tolist(),
                       early=(selected[take]==1).sum(0).tolist(),
                       errors=counts[take].sum(0).tolist(),packets=int(2*take.sum()))
        if 'entry_changed' in y:
            changes=y['entry_changed'][take]
            out[part]['entry_pixels']=[int(changes.min()),int(changes.max())]
    return out,counts


def compare(delta,units,j):
    assert len(delta)>0 and (abs(delta)<=units).all()
    rng=np.random.default_rng([451713,j])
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


def paired(counts,miss,keep,j):
    family,pop,unit,*identity=TESTS[j]
    def errors(field,arm,tag,rule):
        if unit=='identity':
            a,r=CHOICES[arm].index(tag),METHODS.index(rule)
            return sum(counts[k+field+s+arm][keep,a,r,0].astype(int)
                       for k in PAIRS[pop] for s in STATES)
        return sum(miss[(k+field+s+arm,tag)][keep].astype(int) for k in PAIRS[pop] for s in STATES)
    x=errors(*identity[:4])
    y=errors(*identity[4:])
    units=(4 if unit=='identity' else 2)*len(STATES)
    return dict(family=family,cohort=pop,unit=unit,candidate=identity[:4],base=identity[4:],
                n=int(keep.sum())*units,errors=[int(x.sum()),int(y.sum())],**compare(y-x,units,j))


def corners(w,m,keep):
    # Clock from W or L, followed by DP answers from W or L. Only diagonals are causal.
    np.testing.assert_array_equal(w['truth'],m['truth'])
    clock=[w['choices'][:,CHOICES['W'].index('balance_between16')],m['choices'][:,CHOICES['L'].index(MAIN)]]
    points=[]
    for d in (w,m):
        a=d['policies'][...,METHODS.index(DP),0]
        for choice in clock:
            points.append((a[np.arange(N),choice]!=d['truth'][:,0]).sum(1))
    return {name:np.array(points)[:,take].sum(1).tolist()
            for name,take in [('release',keep),('all',np.ones(N,bool))]}


def main():
    out=ROOT/'results.json'
    if not __debug__ or out.exists():
        raise RuntimeError('Keep the first score')
    grid=checked()
    bound=verify()
    keep=grid['keep']
    info,hashes,counts,miss,diagnosis={},{},{},{},{}
    for key in CONDITIONS:
        law=key[:-3]
        field,s,a=key[-3:]
        with np.load(potential(key)) as f:
            d=dict(f)
        y=labels(law,field,s,a,d,grid)
        if label(key).exists():
            with np.load(label(key)) as f:
                assert set(f)==set(y)
                for name,x in y.items():
                    np.testing.assert_array_equal(x,f[name])
        else:
            npz(label(key),**y)
        hashes[label(key).name]=digest(label(key))
        info[key],counts[key]=assess(d,y,useful(law),grid)
        side={name:d[name] for name in ('policies','choices')}
        side['truth']=y['truth']
        if a=='W':
            whole=side
        else:
            diagnosis[key[:-1]]=corners(whole,side,keep)
            del whole
            for i,tag in enumerate(CHOICES['L'][:-1]):
                miss[key,tag]=d['choices'][:,i]!=useful(law)
            flat=key[:-1]+'U'
            miss[flat,FLAT]=(1+(d['flat_margin']>=0).astype('i1'))!=useful(law)
            for name,take in [('all',np.ones(N,bool)),('release',keep)]:
                info[key][name]['timing']=[int(miss[t][take].sum()) for t in [(key,MAIN),(flat,FLAT)]]
        print(key,'scored',flush=True)
        del d,y,side
    comparisons=[paired(counts,miss,keep,j) for j in range(len(TESTS))]
    def passed(family,field=None,names=None):
        rows=[t for t in comparisons if t['family']==family and
              (field is None or t['candidate'][0]==field) and (names is None or t['base'][2] in names)]
        assert rows
        return all(t['passed'] for t in rows)
    flags=dict(ambiguity=True,informative=True,retention=True)
    for k in CONDITIONS:
        for j,slot in enumerate(CLOCKS):
            z=info[k]['all']['clocks'][slot]
            if j==useful(k[:-3]):
                flags['informative'] &= z['min_different']>0
            else:
                flags['ambiguity'] &= z['identical']==z['opposite']==z['identical_tables']==z['exactly_one']==N
            flags['retention'] &= info[k]['release']['clocks'][slot]['safety']['passed']
    good=flags['retention'] and flags['informative'] and flags['ambiguity']
    for field in TYPES:
        flags['system_'+field]=good and passed('system',field)
        flags['memory_'+field]=good and passed('memory',field,['current_logit48'])
        flags['plug_'+field]=good and passed('memory',field,['plug_logit48'])
        flags['readout_'+field]=good and passed('model',field,CLASSIC)
        flags['clock_'+field]=good and passed('ordering',field)
        flags['fisher_'+field]=good and passed('classical',field)
    for claim in ('system','memory','plug','readout','clock','fisher'):
        flags[claim]=all(flags[claim+'_'+k] for k in TARGET)
    flags['adaptive']=bool(ROUTE=='paired' and flags['memory'] and flags['plug'] and
          all(passed('memory',f,['memory_logit48','commit_logit48','profile_logit48']) for f in TARGET))
    flags['new_lens']=flags['memory_H'] and flags['plug_H']
    record=dict(bound=bound,labels=hashes,controllers=CHOICES,methods=METHODS,q_percent=Q,
                conditions=info,corners=diagnosis,tests=comparisons,flags=flags)
    tmp=ROOT/'results.part.json'
    tmp.write_bytes((json.dumps(record,allow_nan=False,separators=(',',':'))+'\n').encode())
    tmp.replace(out)
    print(flags)
    print(digest(out))


if __name__=='__main__':
    main()
