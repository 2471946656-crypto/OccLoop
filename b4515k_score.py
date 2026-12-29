"""A single score of frozen B45.15k predictions, after all camera banks are published."""
import math,json
import numpy as np
from b4514_packets import references
from b4515_grid import npz
from b4515_score import safety
from b4515d_score import sign_test
from b4515h_score import image_rows
from b4515k_bank import camera,checked,verify,METHODS,old_fit,KNOWN
from b4515k_policy import previous,evidence
from b4515k_spec import (ROOT,CHOICES,STATES,CONDITIONS,SHARD,N,SELECT,CLOCKS,Q,ACTIVE,LATENT,
                         digest,bank,potential,label,useful,TESTS,GROUP,PAIRS,PHYSICAL,load)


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


def labels(k,state,d,g):
    truth=[]
    for j in range(N//SHARD):
        sl=slice(j*SHARD,(j+1)*SHARD)
        with np.load(bank(k,j)) as f:
            raw=dict(f)
        for key in ('seed','keep','beta'):
            np.testing.assert_array_equal(g[key][sl],raw[key])
        pixels=image_rows(camera(raw,state))
        gap=(pixels[:,0]!=pixels[:,1]).sum((-1,-2))
        np.testing.assert_array_equal(pixels[:,0,:5],pixels[:,1,:5])
        if k in ('F','FT'):
            with np.load(bank({'F':'D','FT':'DT'}[k],j)) as f:
                original=image_rows(camera(f,state))
                prefix=4
                np.testing.assert_array_equal(original[:,:,:prefix],pixels[:,:,:prefix])
                np.testing.assert_allclose(f['actual'][:,:,:5],raw['actual'][:,:,:5],atol=1.e-14,rtol=0)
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


def diagnostics(d,g,state,arm,legacy):
    # All model choices are already frozen. Add three labels-only controls.
    obs={k:d[k] for k in ('diff','lag','b','meter')}
    adjust=evidence(obs)[0]
    real=g['beta']*STATES[state][1]
    true_bias=previous(obs,adjust,real,legacy)
    conditional=d['conditional_margin'][:,list(STATES).index(state)]
    return np.column_stack([1+(true_bias>=0),1+(conditional>=0),np.full(N,arm)]).astype('i1')


def assess(d,y,arm,g):
    out={}
    selected=np.column_stack([d['choices'],y['diagnostic']])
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
    rng=np.random.default_rng([451614,j])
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


def paired(counts,keep,j):
    pop,left,c,m,right,b,v=TESTS[j]
    def errors(which,tag,rule):
        a,r=CHOICES.index(tag),METHODS.index(rule)
        return sum(counts[k+s][keep,a,r,0].astype(int) for k in PAIRS[pop] for s in GROUP[which])
    x=errors(left,c,m)
    y=errors(right,b,v)
    assert len(GROUP[left])==len(GROUP[right])
    units=4*len(GROUP[left])
    return dict(cohort=pop,candidate=[left,c,m],base=[right,b,v],n=int(keep.sum())*units,
                errors=[int(x.sum()),int(y.sum())],**compare(y-x,units,j))


def auc(pos,neg):
    ordered=np.sort(neg)
    u=np.searchsorted(ordered,pos,side='left')+np.searchsorted(ordered,pos,side='right')
    return float(u.sum()/(2*len(pos)*len(neg)))


def measures(pool,take,keys,g):
    scores={}
    switch={}
    for k in keys:
        for s,(past,now) in STATES.items():
            margin,prob,offset=pool[k+s]
            use=margin[take]
            y=int(useful(k)==2)
            p=np.exp(-np.logaddexp(0.,-use))
            b=g['beta'][take,None]
            scores[k+s]=dict(n=int(len(b)),nll=np.logaddexp(0.,(1-2*y)*use).mean(0).tolist(),
                             brier=((p-y)**2).mean(0).tolist(),mean_late=p.mean(0).tolist(),
                             mean_state=prob[take].mean(0).tolist(),
                             history_mae=np.abs(offset[take]-past*b).mean(0).tolist(),
                             current_mae=np.abs(offset[take]-now*b).mean(0).tolist())
            switch[k+s]=prob[take,2:].sum(1)
    def merged(which):
        return np.concatenate([switch[k+s] for k in keys for s in which])
    stable,changed=merged('CS'),merged('JR')
    return dict(conditions=scores,change_auc=auc(changed,stable),
                mean_static=float(stable.mean()),mean_change=float(changed.mean()))


def main():
    out=ROOT/'results.json'
    if not __debug__ or out.exists():
        raise RuntimeError('Keep the first score')
    grid=checked()
    bound=verify()
    legacy=old_fit(KNOWN)
    keep=grid['keep']
    info,hashes,counts,pool={},{},{},{}
    for key in CONDITIONS:
        law,s=key[:-1],key[-1]
        with np.load(potential(key)) as f:
            d=dict(f)
        y=labels(law,s,d,grid)
        arm=useful(law)
        y['diagnostic']=diagnostics(d,grid,s,arm,legacy)
        npz(label(key),**y)
        hashes[label(key).name]=digest(label(key))
        info[key],counts[key]=assess(d,y,arm,grid)
        pool[key]=(d['margins'][:,-len(LATENT):],d['state_prob'],d['offset'])
        print(key,'scored',flush=True)
        del d,y
    metrics={part:{p:measures(pool,take,keys,grid) for p,keys in PAIRS.items()}
             for part,take in [('all',np.ones(N,bool)),('release',keep)]}
    comparisons=[paired(counts,keep,j) for j in range(len(TESTS))]
    def passed(test):
        found=[t for t in comparisons if test(t)]
        assert found
        return all(t['passed'] for t in found)
    stable=passed(lambda t:t['candidate'][:2]==['S','mix'] and t['base'][:2]==['S','fisher16'])
    strong=passed(lambda t:t['candidate']==['all','mix','one_guard_dp'])
    changed=passed(lambda t:t['candidate'][:2]==['changes','mix'] and t['base'][1]=='persistent')
    changed=changed and all(x['change_auc']>.5 for x in metrics['release'].values())
    flags=dict(stable_gain=stable,beyond_controls=strong,switch_gain=changed,
               ambiguity=True,informative=True,retention=True)
    for k in CONDITIONS:
        for j,slot in enumerate(CLOCKS):
            z=info[k]['all']['clocks'][slot]
            if j==useful(k[:-1]):
                flags['informative'] &= z['min_different']>0
            else:
                flags['ambiguity'] &= z['identical']==z['opposite']==z['identical_tables']==z['exactly_one']==N
            flags['retention'] &= info[k]['release']['clocks'][slot]['safety']['passed']
    record=dict(bound=bound,labels=hashes,controllers=CHOICES,methods=METHODS,q_percent=Q,
                conditions=info,metrics=metrics,tests=comparisons,flags=flags)
    tmp=ROOT/'results.part.json'
    tmp.write_bytes((json.dumps(record,allow_nan=False,separators=(',',':'))+'\n').encode())
    tmp.replace(out)
    print(flags)
    print(digest(out))


if __name__=='__main__':
    main()
