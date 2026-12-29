"""B45.15m independent checks of physical exclusions, downstream decisions, and inference.
Only NumPy and standard library. The separate optical audit reconstructs scheduling margins.
"""
from hashlib import sha256
import json
from decimal import Decimal,localcontext
from math import comb
import numpy as np
import b4515h_review as original
import b4515k_calcheck as calc
import b4515m_calcheck as local

ROOT=local.ROOT
WHOLE=['raw_between16','balance_between16','fisher16','linear','mix','instant']
SAME=['raw_logit48','balance_logit48','shared_mean','shared_median','shared_plane13',
      'shared_weighted','shared_fisher16','shared_fisher48','shared_view0','shared_view1']
DP='one_guard_dp'
MAIN='shared_logit48'
CLOCKS={'W':['N','A','B',*WHOLE,'oracle'],'L':['N','A','B',MAIN,*SAME,'oracle']}
METHODS=original.METHODS
SCORE='2bd953743539cf64cdb69cc53b53738f37b4e9e91fad9b6077f97ded507b5c5c'
BOUND='b67e5accba01a35ff0d1284bd0497093b0669ccfce09de1b6d58abb4b0e51e6a'
ORDER=original.ORDER
STATES='CJ'
TYPES='GRT'
PAIRS={'FD':['F','D'],'T':['FT','DT']}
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
    gaps={s:[] for s in STATES}
    changed={f+s+t:[] for s in STATES for f in TYPES for t in 'WL'}
    first=law[0]=='F'
    for batch in range(24):
        a=bank(law,batch,g)
        if first:
            b=bank('D'+law[1:],batch,g)
            for k in ['hom','parameters','polarity','width','jitter']:
                same(a[k],b[k])
            equal(a['actual'][:,:,:5],b['actual'][:,:,:5],1.e-14)
        for j,s in enumerate(STATES):
            x=unpack(a,j)
            # One common entry belongs to both worlds. Recompute differences after substitution.
            tag=('shift_' if j else '')+'color'
            assert a[tag].shape==(40,3,3,2,120,160)
            x[:,:,4]=0
            gap=(x[:,0]!=x[:,1]).sum((2,3))
            gaps[s].append(gap)
            assert (gap[:,:5]==0).all()
            if first:
                y=unpack(b,j)
                same(x[:,:,:4],y[:,:,:4])
                del y
                for m,k in enumerate(TYPES):
                    for l,t in enumerate('LW'):
                        delta=(a[tag][:,m,l]!=b[tag][:,m,l]).sum((1,2,3))
                        changed[k+s+t].append(delta)
            del x
    return {k:np.vstack(v) for k,v in gaps.items()},{k:np.concatenate(v) for k,v in changed.items() if v}


def replay(d,models,arm,target):
    remove=['original','choices','channel_gain','margins','flat_margin','flat_gain']
    core={k:v for k,v in d.items() if k not in remove}
    core['choices']=d['original']
    original.recalc(core,*models)
    assert np.isfinite(d['margins']).all()
    assert (d['channel_gain']>0).all() and (d['channel_gain'][:,:,1]==1).all()
    selected=1+(d['margins']>=0).astype('i1')
    indices=np.hstack([np.tile([0,1,2],(960,1)),selected])
    same(indices,d['choices'])
    if arm=='L':
        assert np.isfinite(d['flat_margin']).all()
        assert (d['flat_gain']>0).all() and (d['flat_gain'][:,:,1]==1).all()
    return np.column_stack([indices,np.full(960,target)])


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
        equal(cdf,.05/144,1.e-10)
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
    tests=[]
    def add(family,fields,methods,unit='identity'):
        for f,g in fields:
            for label in ('FD','T'):
                tests.append((family,label,unit,[f,*methods[0]],[g,*methods[1]]))
    all_fields=['GG','RR','TT']
    for arm,refs,tag in [('W',WHOLE,'system'),('L',SAME,'same')]:
        for name in refs:
            add(tag,all_fields,(['L',MAIN,DP],[arm,name,DP]))
    for name in ['balance_between16','linear']:
        add('classical',all_fields,(['L','shared_fisher48',DP],['W',name,DP]))
    for method in [DP,'one_blind']:
        add('decoder',all_fields,(['L',MAIN,'one_pair'],['L',MAIN,method]))
    add('ordering',all_fields,(['L',MAIN,''],['U',MAIN,'']),'timing')
    for unit,m in [('timing',''),('identity',DP)]:
        add('geometry',['RT'],(['L',MAIN,m],['L',MAIN,m]),unit)
    return tests


def compare(records,loss,clock,keep):
    assert len(records)==len(order())==130
    for i,(row,(family,pop,mode,x,y)) in enumerate(zip(records,order())):
        assert (family,pop,mode,x,y)==tuple(row[k] for k in ['family','cohort','unit','candidate','base'])
        def amount(field,arm,c,m):
            selected=[k+field+s+arm for k in PAIRS[pop] for s in STATES]
            if mode=='identity':
                return sum(loss[key][keep,CLOCKS[arm].index(c),[DP,'one_pair','one_blind'].index(m)].astype(int)
                           for key in selected)
            return sum(clock[key][keep].astype(int) for key in selected)
        u,v=amount(*x),amount(*y)
        assert [u.sum(),v.sum()]==row['errors']
        units=(4 if mode=='identity' else 2)*len(STATES)
        assert row['n']==864*units
        delta=v-u
        win,lose=int((delta>0).sum()),int((delta<0).sum())
        assert [win,lose,len(delta)-win-lose]==[row['wins'],row['losses'],row['ties']]
        n=win+lose
        tail=min(1<<n,2*sum(comb(n,z) for z in range(1+min(win,lose))))
        with localcontext() as ctx:
            ctx.prec=18
            assert str(Decimal(tail)/(1<<n))==row['p'] and tail==int(row['tail'])
        unique,freq=np.unique(delta,return_counts=True)
        seed=[451634,i]
        boot=np.random.default_rng(seed).multinomial(864,freq/864,size=20000)
        means=(boot@unique)*(100./units)/864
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
        word=verdict(130)
        assert row['passed']==(word=='lower') and row['worse']==(word=='higher')


def main():
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    local.verify()
    result=checked(ROOT/'results.json',SCORE)
    lock=checked(ROOT/'bound.json',BOUND)
    assert lock['states']==list(STATES) and lock['fields']==list(TYPES)
    assert result['controllers']==lock['clocks']==CLOCKS
    assert result['methods']==lock['methods']==METHODS and result['q_percent']==[0,5]
    assert result['bound']==BOUND and len(result['labels'])==48 and len(lock['sha256'])==148
    keys={k+f+s+a for pair in PAIRS.values() for k in pair for f in TYPES for s in STATES for a in 'WL'}
    assert set(lock['conditions'])==set(result['conditions'])==keys
    assert lock['legacy']==calc.CAL
    for name,h in {**lock['sha256'],**result['labels']}.items():
        checked(ROOT/name,h)
    models=[checked(ROOT.parent/folder/'model.json',lock[tag]) for folder,tag in [('value','pair'),('gain','gate')]]
    with np.load(ROOT/'design.npz') as f:
        g=dict(f)
    same(original.TIMES,g['stamps'])
    same(ORDER,g['select'])
    keep=g['keep']
    assert len(np.unique(g['seed']))==960 and (keep.reshape(48,20).sum(1)==18).all()
    assert ((.004<=abs(g['beta']))&(abs(g['beta'])<=.008)).all()
    parts={'all':np.ones(960,bool),'release':keep}
    tested=[METHODS.index(k) for k in [DP,'one_pair','one_blind']]
    loss,timing={},{}
    flags=dict(retention=True,informative=True,ambiguity=True)
    units=0
    for law in ['F','D','FT','DT']:
        target=1 if law[0]=='F' else 2
        gaps,entries=image_check(law,g)
        for s in STATES:
            truth=None
            reference=None
            for field in TYPES:
                corner,controls=[],[]
                base=law+field+s
                for arm in 'WL':
                    key=base+arm
                    with np.load(ROOT/(key+'_potential.npz')) as f:
                        d=dict(f)
                    chosen=replay(d,models,arm,target)
                    with np.load(ROOT/(key+'_labels.npz')) as f:
                        d.update(dict(f))
                    same(d['different_pixels'],gaps[s])
                    entry=entries.get(field+s+arm)
                    if entry is not None:
                        same(entry,d['entry_changed'])
                    if truth is None:
                        truth=d['truth']
                        reference=d['center'][:,:,:,[0,1,2,3,5,6,7,8]]
                    else:
                        same(truth,d['truth'])
                        equal(reference,d['center'][:,:,:,[0,1,2,3,5,6,7,8]],1.e-12)
                    assert (truth==truth[:,:1]).all() and (truth.sum(2)==1).all()
                    which='balance_between16' if arm=='W' else MAIN
                    slot=chosen[:,CLOCKS[arm].index(which)]
                    controls.append(slot)
                    mistakes=(d['policies']!=truth[...,None,None]).sum(2,dtype='i1')
                    corner.append(mistakes[...,tested[0],0])
                    cost=np.stack([mistakes[np.arange(960),i] for i in chosen.T],axis=1)
                    loss[key]=cost[:,:,tested,0]
                    units+=d['policies'].size
                    assert (cost[chosen!=target]==1).all()
                    if arm=='L':
                        timing[key]=slot!=target
                        timing[base+'U']=np.where(d['flat_margin']<0.,1,2)!=target
                    for split,take in parts.items():
                        stat=result['conditions'][key][split]
                        assert stat['packets']==2*take.sum()
                        same(cost[take].sum(0),stat['errors'])
                        same((chosen[take]==target).sum(0),stat['hits'])
                        same((chosen[take]==1).sum(0),stat['early'])
                        if arm=='L':
                            same([timing[base+t][take].sum() for t in 'LU'],stat['timing'])
                        if entry is not None:
                            same([entry[take].min(),entry[take].max()],stat['entry_pixels'])
                        for j,clock in enumerate('NAB'):
                            x=stat['clocks'][clock]
                            physical(d,j,take,x)
                            if split=='release':
                                flags['retention'] &= x['safety']['passed']
                            elif j==target:
                                flags['informative'] &= x['min_different']>0
                            else:
                                flags['ambiguity'] &= x['identical']==x['opposite']==x['identical_tables']==x['exactly_one']==960
                    del d
                for split,take in parts.items():
                    values=[np.take_along_axis(z[take],t[take,None],axis=1).sum() for z in corner for t in controls]
                    same(values,result['corners'][base][split])
            print(law,s,'three displacement fields and two observation systems checked',flush=True)
    assert units==61378560
    compare(result['tests'],loss,timing,keep)
    ok=[t['passed'] for t in result['tests']]
    flags['same_sensor']=all(ok[48:84])
    flags['shared']=all(ok[42:48])
    flags['classical']=all(ok[96:108])
    flags['timing']=all(ok[120:126])
    flags['geometry']=all(ok[126:])
    good=all(flags[k] for k in ['retention','informative','ambiguity'])
    flags['joint']=good and all(ok[:36])
    for i,key in enumerate(TYPES):
        flags['joint_'+key]=good and all(ok[6*b+2*i+j] for b in range(6) for j in (0,1))
        flags['shift_'+key]=all(ok[42+2*i:44+2*i])
    assert flags==result['flags']
    print(units,'conditional answers, 144 physical conditions and 130 comparisons verified.')


if __name__=='__main__':
    main()
