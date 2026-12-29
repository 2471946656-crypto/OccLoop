"""Independent NumPy-only audit of the complete B45.15k decision and scoring record."""
from hashlib import sha256
import json
from decimal import Decimal,localcontext
from math import comb
import numpy as np
import b4515h_review as original
import b4515k_calcheck as calc

ROOT=calc.ROOT
CLOCKS=calc.CLOCKS
METHODS=original.METHODS
SCORE='5e6b6828c8b50363292a2f268fee71a247f55ee1305e0daf7318fde0d845a88c'
BOUND='a4245efa39af7b8a7b14f54158ef447d14c86c2e67f3ca0d462220c53695ae3f'
ORDER=original.ORDER
STATES='CSJR'
PAIRS={'FD':['F','D'],'T':['FT','DT']}
GROUPS=dict(C='C',S='S',J='J',R='R',stable='CS',changes='JR',all='CSJR')
same=np.testing.assert_array_equal
equal=calc.close


def checked(path,expected):
    data=path.read_bytes()
    assert sha256(data).hexdigest()==expected,path
    if path.suffix=='.json':
        return json.loads(data)


def bank(law,shard,g):
    with np.load(ROOT/'bank'/f'{law}_{shard:02d}.npz') as f:
        d=dict(f)
    for tag in ('seed','keep','beta'):
        same(d[tag],g[tag][40*shard:40*shard+40])
    return d


def unpack(d,shift):
    # Compare pairs directly from the two banks and reconstruct each clock's gaps.
    t='shift_' if shift else ''
    counts=d[t+'counts']
    a=d[t+'index']
    v=d[t+'pixels']
    assert len(v)==len(a)==counts.sum() and v.min()>0 and a.max()<19200
    line=np.repeat(np.arange(counts.size),counts.ravel())
    assert (((np.diff(a.astype(int))>0)|(np.diff(line)>0))).all()
    x=np.zeros((counts.size,19200),'u1')
    x[line,a]=v
    x=x.reshape(40,2,11,2,-1)
    same(x[:,0,:5],x[:,1,:5])
    return x


def image_check(law,g):
    gaps={k:[] for k in STATES}
    entry={k:[] for k in STATES}
    first=law[0]=='F'
    for batch in range(20):
        a=bank(law,batch,g)
        if first:
            b=bank('D'+law[1:],batch,g)
            for key in ['hom','parameters','polarity','width','jitter']:
                same(a[key],b[key])
            equal(a['actual'][:,:,:5],b['actual'][:,:,:5],1.e-14)
        for shift in [0,1]:
            x=unpack(a,shift)
            diff=(x[:,0]!=x[:,1]).sum((2,3))
            if first:
                y=unpack(b,shift)
                same(x[:,:,:4],y[:,:,:4])
                change=(x[:,0,4]!=y[:,0,4]).sum((1,2))
                assert (change>0).all()
                del y
            for s in ('SJ' if shift else 'CR'):
                gaps[s].append(diff)
                if first:
                    entry[s].append(change)
            del x
    return {k:(np.vstack(gaps[k]),np.concatenate(entry[k]) if first else None) for k in STATES}


def replay(d,models,fit,prior,cut,s,g):
    remove={'original','choices','state_prob','margins','conditional_margin','offset','b','lag','diff','meter'}
    core={k:v for k,v in d.items() if k not in remove}
    core['choices']=d['original']
    original.recalc(core,*models)
    z={k:d[k] for k in ('b','lag','diff','meter')}
    result=calc.calculate(z,fit,prior,cut)
    for k,v in result.items():
        if k=='choices':
            same(v,d[k])
        else:
            equal(v,d[k],1.e-8)
    equal(d['state_prob'].sum(1),np.ones(800))
    assert not (d['state_prob']<0).any()
    same(d['choices'][:,7],d['original'][:,0,0])
    t=STATES.index(s)
    _,factor=calc.inputs(z)
    v=prior['models']['union']['weights'][0]
    corrected=(d['diff'][:,4]-calc.NOW[t]*g['beta'][:,None])/d['lag'][:,4,None]
    score=factor*(np.clip(corrected,-2.,2.)@v)
    cutoff=prior['thresholds']['fisher16']['cut']
    return np.column_stack([result['choices'],1+(score>=cutoff),1+(result['conditional_margin'][:,t]>=0)])


def physical(d,clock,take,row):
    m=d['mask'][take,clock]
    y=d['truth'][take,clock]
    a=d['policies'][take,clock]
    assert np.isin(y,[0,1]).all()
    ok=(d['cuts'][take,clock]&3)==0
    candidates=ok[...,::2].any(-1).astype(int)+2*ok[...,1::2].any(-1)
    same(m,candidates)
    ref=d['true_paths'][take,clock]
    safety=row['safety']
    assert ref.any(-1).all()
    n=len(m)
    lost=(m==0)|((m!=3)&(m!=y+1))
    outside=~np.isin(a,[0,1])|((m[...,None,None]&(1<<a.clip(0,1)))==0)
    missing=(a<0).any((-1,-2))|(m==4)|(y<0)
    expected=dict(groups=n,n=m.size,correct=(m==y+1).sum(),ambiguous=(m==3).sum(),
                  wrong=((m>0)&(m<3)&(m!=y+1)).sum(),empty=(m==0).sum(),
                  excluded=lost.sum(),lost_groups=lost.any(1).sum(),missing=missing.sum(),
                  invalid=(d['bad_input'][take,clock]|~d['available'][take,clock]).sum(),
                  references=ref.sum(),removed=(ref&~ok).sum(),outside=outside.sum())
    for k,v in expected.items():
        assert safety[k]==v,(k,safety[k],v)
    equal(safety['max_error'],d['max_error'][take,clock].max())
    p=safety['upper']
    f=safety['lost_groups']
    if f<n:
        cdf=sum(comb(n,i)*p**i*(1-p)**(n-i) for i in range(f+1))
        equal(cdf,.05/48,1.e-10)
    else:
        assert p==1.
    assert safety['passed']==(p<.01 and not any(safety[k] for k in ['invalid','removed','missing','outside','lost_groups']))
    delta=d['different_pixels'][take][:,ORDER[clock]].sum(1)
    assert [int(delta.min()),int(delta.max()),int((delta==0).sum())]==[
        row[k] for k in ['min_different','max_different','identical']]
    assert (y[:,0]!=y[:,1]).sum()==row['opposite']
    assert (a[:,0]==a[:,1]).all((1,2)).sum()==row['identical_tables']
    err=a!=y[...,None,None]
    assert (err[:,0]!=err[:,1]).all((1,2)).sum()==row['exactly_one']
    v=d['target'][take,clock]
    equal(abs(v[:,0]-v[:,1]).max(),row['ideal_rate_gap'])


def metric_check(pred,metrics,take,group,g):
    positive=[]
    negative=[]
    for law in group:
        for j,s in enumerate(STATES):
            name=law+s
            observed=metrics['conditions'][name]
            z,prob,theta=pred[name]
            x=z[take]*(-1 if name[0]=='F' else 1)
            nll=np.logaddexp(0.,-x)
            assert observed['n']==len(x)
            equal(nll.mean(0),observed['nll'])
            equal(((1-np.exp(-nll))**2).mean(0),observed['brier'])
            equal((.5+.5*np.tanh(z[take]/2)).mean(0),observed['mean_late'])
            equal(prob[take].mean(0),observed['mean_state'])
            for tag,f in [('history',calc.PAST),('current',calc.NOW)]:
                equal(abs(theta[take]-g['beta'][take,None]*f[j]).mean(0),observed[tag+'_mae'])
            (positive if j>1 else negative).extend(prob[take,2]+prob[take,3])
    # Mann-Whitney statistic from midranks with ties.
    samples=positive+negative
    levels,codes,freq=np.unique(samples,return_inverse=True,return_counts=True)
    pos=np.bincount(codes[:len(positive)],minlength=len(levels))
    neg=freq-pos
    count=np.sum(pos*(np.cumsum(neg)-neg/2))
    equal(count/(len(positive)*len(negative)),metrics['change_auc'])
    equal(np.mean(positive),metrics['mean_change'])
    equal(np.mean(negative),metrics['mean_static'])


def order():
    dp='one_guard_dp'
    a=[]
    def add(left,right):
        a.extend([(population,left,right) for population in PAIRS])
    for base in ['fisher16','mean','median','fitted','linear','instant','persistent']:
        for t in ['C','S','J','R','all']:
            add([t,'mix',dp],[t,base,dp])
    for base in ['persistent','linear']:
        for t in ['changes','stable']:
            add([t,'mix',dp],[t,base,dp])
    for rule in [dp,'one_blind']:
        add(['all','mix','one_pair'],['all','mix',rule])
    for name,left,right in [('fisher16','C','S'),('fitted','S','R'),('mix','C','S')]:
        add([left,name,dp],[right,name,dp])
    return a


def compare(records,loss,keep):
    assert len(records)==len(order())==88
    for i,(row,(pop,x,y)) in enumerate(zip(records,order())):
        assert (pop,x,y)==(row['cohort'],row['candidate'],row['base'])
        def amount(state,c,m):
            return sum(loss[k+s][keep,CLOCKS.index(c),METHODS.index(m),0].astype(int)
                       for k in PAIRS[pop] for s in GROUPS[state])
        u,v=amount(*x),amount(*y)
        assert [u.sum(),v.sum()]==row['errors']
        units=4*len(GROUPS[x[0]])
        assert row['n']==720*units
        delta=v-u
        win,lose=int((delta>0).sum()),int((delta<0).sum())
        assert [win,lose,len(delta)-win-lose]==[row['wins'],row['losses'],row['ties']]
        n=win+lose
        tail=min(1<<n,2*sum(comb(n,z) for z in range(1+min(win,lose))))
        with localcontext() as ctx:
            ctx.prec=18
            assert str(Decimal(tail)/(1<<n))==row['p'] and tail==int(row['tail'])
        unique,freq=np.unique(delta,return_counts=True)
        seed=[451614,i]
        boot=np.random.default_rng(seed).multinomial(720,freq/720,size=20000)
        means=(boot@unique)*(100./units)/720
        lo,hi=np.percentile(means,[2.5,97.5])
        equal(row['ci_points'],[lo,hi])
        equal(row['gain_points'],delta.mean()*100/units)
        def verdict(size):
            if tail*20*size<(1<<n):
                if win>lose and v.sum()>u.sum() and lo>0:
                    return 'lower'
                if win<lose and v.sum()<u.sum() and hi<0:
                    return 'higher'
            return 'unresolved'
        word=verdict(88)
        assert row['passed']==(word=='lower') and row['worse']==(word=='higher')


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    fit,_=calc.check()
    prior=calc.earlier.model()
    cut=calc.earlier.old.model()['thresholds']['aligned_fit']['cut']
    r=checked(ROOT/'results.json',SCORE)
    lock=checked(ROOT/'bound.json',BOUND)
    assert r['bound']==BOUND and len(lock['sha256'])==98 and len(r['labels'])==16
    assert r['controllers']==lock['clocks']==CLOCKS and r['methods']==lock['methods']==METHODS
    assert r['q_percent']==[0,5] and lock['states']==list(STATES)
    assert set(lock['conditions'])==set(r['conditions'])=={k+s for v in PAIRS.values() for k in v for s in STATES}
    for name,h in {**lock['sha256'],**r['labels']}.items():
        checked(ROOT/name,h)
    models=[checked(ROOT.parent/folder/'model.json',lock[tag]) for folder,tag in [('value','pair'),('gain','gate')]]
    with np.load(ROOT/'design.npz') as f:
        g=dict(f)
    same(original.TIMES,g['stamps'])
    same(ORDER,g['select'])
    keep=g['keep']
    assert len(np.unique(g['seed']))==800 and (keep.reshape(40,20).sum(1)==18).all()
    assert ((.004<=abs(g['beta']))&(abs(g['beta'])<=.008)).all()
    parts={'all':np.ones(800,bool),'release':keep}
    units=0
    loss,pred={},{}
    flags=dict(retention=True,informative=True,ambiguity=True)
    for law in ['F','D','FT','DT']:
        gaps=image_check(law,g)
        base={}
        for s in STATES:
            key=law+s
            with np.load(ROOT/(key+'_potential.npz')) as f:
                d=dict(f)
            chosen=replay(d,models,fit,prior,cut,s,g)
            with np.load(ROOT/(key+'_labels.npz')) as f:
                d.update(dict(f))
            gap,entry=gaps[s]
            same(d['different_pixels'],gap)
            if entry is not None:
                same(entry,d['entry_changed'])
            if s in 'CS':
                base[s]={x:d[x] for x in ['diff','b','meter','lag','offset']}
            else:
                early,late=(base[k] for k in ('CS' if s=='J' else 'SC'))
                for name in ['b','offset']:
                    same(early[name],d[name])
                for name in ['diff','lag']:
                    same(early[name][:,:4],d[name][:,:4])
                    same(late[name][:,4],d[name][:,4])
                same(late['meter'],d['meter'])
            arm=1 if law[0]=='F' else 2
            clocks=np.column_stack([chosen,np.full(800,arm)])
            same(clocks[:,-3:],d['diagnostic'])
            assert (d['truth']==d['truth'][:,:1]).all()
            mistakes=(d['policies']!=d['truth'][...,None,None]).sum(2,dtype='i1')
            cost=np.stack([mistakes[np.arange(800),i] for i in clocks.T],axis=1)
            loss[key]=cost
            units+=d['policies'].size
            pred[key]=(d['margins'][:,-4:],d['state_prob'],d['offset'])
            assert (cost[clocks!=arm]==1).all()
            for scope,take in parts.items():
                stat=r['conditions'][key][scope]
                assert stat['packets']==2*take.sum()
                same(cost[take].sum(0),stat['errors'])
                same((clocks[take]==arm).sum(0),stat['hits'])
                same((clocks[take]==1).sum(0),stat['early'])
                if entry is not None:
                    same([entry[take].min(),entry[take].max()],stat['entry_pixels'])
                for j,clock in enumerate('NAB'):
                    x=stat['clocks'][clock]
                    physical(d,j,take,x)
                    if scope=='release':
                        flags['retention'] &= x['safety']['passed']
                    elif j==arm:
                        flags['informative'] &= x['min_different']>0
                    else:
                        flags['ambiguity'] &= x['identical']==x['opposite']==x['identical_tables']==x['exactly_one']==800
            del d
        for s in STATES:
            if law[0]=='D':
                same(pred['F'+law[1:]+s][-1],pred[law+s][-1])
        print(law,'four camera histories checked',flush=True)
    assert units==17049600
    for scope,take in parts.items():
        for name,laws in PAIRS.items():
            metric_check(pred,r['metrics'][scope][name],take,laws,g)
    compare(r['tests'],loss,keep)
    def all_lower(indices):
        return all(r['tests'][i-1]['passed'] for i in indices)
    flags['stable_gain']=all_lower([3,4])
    flags['beyond_controls']=all_lower([10*k+j for k in range(7) for j in (9,10)])
    flags['switch_gain']=all_lower([71,72]) and all(x['change_auc']>.5 for x in r['metrics']['release'].values())
    assert flags==r['flags']
    print('Verified 17049600 answers, 48 retention checks, state scores and all 88 formal contrasts.')


if __name__=='__main__':
    main()
