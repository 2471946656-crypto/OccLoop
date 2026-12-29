"""Independent NumPy-only audit of the complete B45.15l decision and scoring record."""
from hashlib import sha256
import json
from decimal import Decimal,localcontext
from math import comb
import numpy as np
import b4515h_review as original
import b4515k_calcheck as calc

import b4515l_calcheck as local

ROOT=local.ROOT
OLD=calc.CLOCKS[:-3]
NAMES=local.NAMES
CLOCKS={'W':OLD+[('local_'+x if x in ('mean','median','fisher16') else x) for x in NAMES]+['oracle'],
        'M':['N','A','B',*NAMES,'oracle']}
DP='one_guard_dp'
MAIN='logit48'
METHODS=original.METHODS
SCORE='35ed024e1153d338f2f015c4bc78181f0c4b25715e0d3cc66345e1454214a1c8'
BOUND='bf1b474e0b5c48aecce09414f185a7cc2a045d25bb8bddd3327532e2b38daab7'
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
    diffs={k:[] for k in STATES}
    changed={k+t:[] for k in STATES for t in 'WM'}
    first=law[0]=='F'
    for batch in range(22):
        a=bank(law,batch,g)
        if first:
            b=bank('D'+law[1:],batch,g)
            for k in ['hom','parameters','polarity','width','jitter']:
                same(a[k],b[k])
            equal(a['actual'][:,:,:5],b['actual'][:,:,:5],1.e-14)
        for shift in [0,1]:
            x=unpack(a,shift)
            diff=(x[:,0]!=x[:,1]).sum((2,3))
            t='shift_' if shift else ''
            u=a[t+'mosaic'].reshape(40,2,-1)
            even=(np.arange(19200)//160+np.arange(19200)%160)%2==0
            same(x[:,0,4][:,:,even],u[:,:,even])
            if first:
                y=unpack(b,shift)
                same(x[:,:,:4],y[:,:,:4])
                w=(x[:,0,4]!=y[:,0,4]).sum((1,2))
                m=(u!=b[t+'mosaic'].reshape(40,2,-1)).sum((1,2))
                assert min(w.min(),m.min())>0
                del y
            for s in ('SJ' if shift else 'CR'):
                diffs[s].append(diff)
                if first:
                    changed[s+'W'].append(w)
                    changed[s+'M'].append(m)
            del x
    return {k:np.vstack(v) for k,v in diffs.items()},{k:np.concatenate(v) for k,v in changed.items() if v}


def replay(d,models,fit,prior,cut,arm,params,target):
    remove={'original','choices','state_prob','margins','conditional_margin','offset','b','lag','diff','meter'}
    core={k:v for k,v in d.items() if k not in remove and not k.startswith(('uniform_','local_'))}
    core['choices']=d['original']
    original.recalc(core,*models)
    if arm=='W':
        z={k:d[k] for k in ('b','lag','diff','meter')}
        result=calc.calculate(z,fit,prior,cut)
        for k,v in result.items():
            if k!='choices':
                equal(v,d[k],1.e-8)
        same(result['choices'][:,7],d['original'][:,0,0])
        equal(d['state_prob'].sum(1),np.ones(880))
        same(d['local_b'],z['b'])
        prefix=result['choices']
    else:
        prefix=np.tile([0,1,2],(880,1))
    p=params['whole' if arm=='W' else 'mosaic']
    def from_fields(tag,model):
        obs={k:d[tag+'_'+k] for k in local.INPUTS}
        scores=local.activate(obs,model)
        equal(d[tag+'_margins'],scores,1.e-7)
        return obs,np.where(scores<0,1,2)
    z,fitted=from_fields('local',p)
    z.update(level=-z['level'],raw=-z['raw'])
    reverse=np.where(local.activate(z,p)<0,1,2)
    timed={'local':fitted!=target,'flipped':reverse!=target}
    if arm=='M':
        x,flat=from_fields('uniform',params['flat'])
        same(z['b'],x['b'])
        same(flat,d['uniform_choices'])
        timed['uniform']=flat!=target
    same(np.hstack([prefix,fitted]),d['choices'])
    return np.column_stack([prefix,fitted,np.full(880,target)]),timed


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
        equal(cdf,.05/96,1.e-10)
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


def order():
    cases=[]
    def add(state,base,modifier='W',candidate=MAIN,decoder=DP,ref=DP,mode='identity'):
        cases.extend((p,mode,state,['M',candidate,decoder],[modifier,base,ref]) for p in PAIRS)
    for x in ['between16','fisher16','linear','mix','instant']:
        add('all',x)
        if x not in ('instant','fisher16'):
            for s in STATES:
                add(s,x)
    for x in NAMES:
        if x!=MAIN:
            add('all',x,'M')
    for y in ['between16','linear']:
        add('all',y,candidate='fisher48')
    for y in [DP,'one_blind']:
        add('all',MAIN,'M',MAIN,'one_pair',y)
    add('all',MAIN,'U',MAIN,'','','timing')
    return cases


def compare(records,loss,clock,keep):
    assert len(records)==len(order())==64
    for i,(row,(pop,mode,which,x,y)) in enumerate(zip(records,order())):
        assert (pop,mode,which,x,y)==tuple(row[k] for k in ['cohort','unit','condition','candidate','base'])
        def amount(arm,c,m):
            selected=[k+s for k in PAIRS[pop] for s in GROUPS[which]]
            if mode=='identity':
                return sum(loss[key+arm][keep,CLOCKS[arm].index(c),METHODS.index(m),0].astype(int)
                           for key in selected)
            z='local' if arm=='M' else 'uniform'
            return sum(clock[key+'M'][z][keep,NAMES.index(c)].astype(int) for key in selected)
        u,v=amount(*x),amount(*y)
        assert [u.sum(),v.sum()]==row['errors']
        units=(4 if mode=='identity' else 2)*len(GROUPS[which])
        assert row['n']==792*units
        delta=v-u
        win,lose=int((delta>0).sum()),int((delta<0).sum())
        assert [win,lose,len(delta)-win-lose]==[row['wins'],row['losses'],row['ties']]
        n=win+lose
        tail=min(1<<n,2*sum(comb(n,z) for z in range(1+min(win,lose))))
        with localcontext() as ctx:
            ctx.prec=18
            assert str(Decimal(tail)/(1<<n))==row['p'] and tail==int(row['tail'])
        unique,freq=np.unique(delta,return_counts=True)
        seed=[451624,i]
        boot=np.random.default_rng(seed).multinomial(792,freq/792,size=20000)
        means=(boot@unique)*(100./units)/792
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
        word=verdict(64)
        assert row['passed']==(word=='lower') and row['worse']==(word=='higher')


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    params=local.verify()
    fit,_=calc.check()
    prior=calc.earlier.model()
    cut=calc.earlier.old.model()['thresholds']['aligned_fit']['cut']
    r=checked(ROOT/'results.json',SCORE)
    lock=checked(ROOT/'bound.json',BOUND)
    assert r['bound']==BOUND and len(lock['sha256'])==124 and len(r['labels'])==32
    assert r['controllers']==lock['clocks']==CLOCKS and r['methods']==lock['methods']==METHODS
    assert r['q_percent']==[0,5] and lock['states']==list(STATES)
    assert set(lock['conditions'])==set(r['conditions'])=={k+s+a for v in PAIRS.values() for k in v for s in STATES for a in 'WM'}
    for name,h in {**lock['sha256'],**r['labels']}.items():
        checked(ROOT/name,h)
    models=[checked(ROOT.parent/folder/'model.json',lock[tag]) for folder,tag in [('value','pair'),('gain','gate')]]
    with np.load(ROOT/'design.npz') as f:
        g=dict(f)
    same(original.TIMES,g['stamps'])
    same(ORDER,g['select'])
    keep=g['keep']
    assert len(np.unique(g['seed']))==880 and (keep.reshape(44,20).sum(1)==18).all()
    assert ((.004<=abs(g['beta']))&(abs(g['beta'])<=.008)).all()
    parts={'all':np.ones(880,bool),'release':keep}
    assert keep.sum()==792 and lock['legacy']==calc.CAL
    loss,timing={},{}
    flags=dict(retention=True,informative=True,ambiguity=True)
    units=0
    for law in ['F','D','FT','DT']:
        target=1 if law[0]=='F' else 2
        gaps,entries=image_check(law,g)
        base={}
        for s in STATES:
            corner=[]
            controls=[]
            truth=None
            for arm in 'WM':
                key=law+s+arm
                with np.load(ROOT/(key+'_potential.npz')) as f:
                    d=dict(f)
                chosen,check=replay(d,models,fit,prior,cut,arm,params,target)
                with np.load(ROOT/(key+'_labels.npz')) as f:
                    d.update(dict(f))
                same(d['different_pixels'],gaps[s])
                entry=entries.get(s+arm)
                if entry is not None:
                    same(entry,d['entry_changed'])
                if truth is not None:
                    same(truth,d['truth'])
                else:
                    truth=d['truth']
                same(chosen[:,:3],np.tile([0,1,2],(880,1)))
                assert (truth==truth[:,:1]).all() and (truth.sum(2)==1).all()
                which='between16' if arm=='W' else MAIN
                controls.append(chosen[:,CLOCKS[arm].index(which)])
                mistakes=(d['policies']!=truth[...,None,None]).sum(2,dtype='i1')
                corner.append(mistakes[...,METHODS.index(DP),0])
                cost=np.stack([mistakes[np.arange(880),i] for i in chosen.T],axis=1)
                loss[key]=cost
                timing[key]=check
                units+=d['policies'].size
                assert (cost[chosen!=target]==1).all()
                if arm=='W':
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
                    slope=d['b']
                else:
                    same(slope,d['local_b'])
                for subset,take in parts.items():
                    stat=r['conditions'][key][subset]
                    assert stat['packets']==2*take.sum()
                    same(cost[take].sum(0),stat['errors'])
                    same((chosen[take]==target).sum(0),stat['hits'])
                    same((chosen[take]==1).sum(0),stat['early'])
                    assert set(check)==set(stat['timing'])
                    for k,v in check.items():
                        same(v[take].sum(0),stat['timing'][k])
                    if entry is not None:
                        same([entry[take].min(),entry[take].max()],stat['entry_pixels'])
                    for j,clock in enumerate('NAB'):
                        x=stat['clocks'][clock]
                        physical(d,j,take,x)
                        if subset=='release':
                            flags['retention'] &= x['safety']['passed']
                        elif j==target:
                            flags['informative'] &= x['min_different']>0
                        else:
                            flags['ambiguity'] &= x['identical']==x['opposite']==x['identical_tables']==x['exactly_one']==880
                del d
            for subset,take in parts.items():
                values=[np.take_along_axis(z[take],t[take,None],axis=1).sum() for z in corner for t in controls]
                same(values,r['corners'][law+s][subset])
        print(law,'two readout modes, four camera histories verified',flush=True)
    assert units==37509120
    compare(r['tests'],loss,timing,keep)
    ok=[t['passed'] for t in r['tests']]
    # Indices are zero-based. Each optics pair is contiguous.
    flags['joint']=all(ok[i] for i in [0,1,10,11,12,13,22,23,32,33]) and flags['retention']
    flags['same_sensor']=all(ok[34:46])
    flags['projection']=all(ok[46:48])
    flags['timing']=all(ok[62:])
    assert flags==r['flags']
    print(units,'conditional answers, all 96 physical cells, 64 comparisons and corner totals verified.')


if __name__=='__main__':
    main()
