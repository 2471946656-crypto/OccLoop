"""NumPy-only independent B45.15j scoring, policies and retained-set checks."""
from pathlib import Path
from decimal import Decimal,localcontext
from math import comb
from hashlib import sha256
import csv,json,math
import numpy as np
import b4515i_review as previous
import b4515j_calcheck as cal

ROOT=Path(__file__).resolve().parent/'b45'/'centering'
SCORE='35487c53df0c503b742c53dce45ae6cc8f52b8bafe9c163d7f8149c80cfb5a59'
BOUND='8107d4bca3e37ff12cba8d3a30e08db25c3c7c84c7136ef8cd3477450404f9f1'
CLOCKS=previous.CLOCKS[:-1]+cal.NEW+['edge_best','classic_best','oracle']
METHODS=previous.METHODS
TIMES,ORDER=previous.TIMES,previous.ORDER
same=np.testing.assert_array_equal
equal=cal.close
LAWS=['F','D','FT','DT']
PAIRS={'FD':['F','D'],'T':['FT','DT']}
OPS={k:[k] for k in LAWS}
OPS.update(PAIRS)


def verified(file,expected):
    body=file.read_bytes()
    assert sha256(body).hexdigest()==expected,file
    if file.suffix=='.json':
        return json.loads(body)


def camera_proof(law,y,grid):
    # Compare sparse pixels frame by frame, without using the renderer's dense representation.
    for j in range(18):
        sl=slice(j*40,j*40+40)
        def inputs(k):
            with np.load(ROOT/'bank'/f'{k}_{j:02d}.npz') as f:
                z=dict(f)
            for name in ['seed','keep']:
                same(grid[name][sl],z[name])
            length=z['counts'].ravel()
            at=np.r_[0,np.cumsum(length,dtype=int)]
            assert at[-1]==len(z['pixels'])==len(z['index'])
            def image(i,w,t,c):
                a,b=at[(((i*2+w)*11+t)*2+c):][:2]
                pix=z['index'][a:b]
                assert (np.diff(pix.astype(int))>0).all()
                return dict(zip(pix.tolist(),z['pixels'][a:b].tolist()))
            return z,image
        z,frame=inputs(law)
        paired={'F':'D','FT':'DT'}
        if law in paired:
            ref,other=inputs(paired[law])
            equal(z['actual'][:,:,:5],ref['actual'][:,:,:5],1.e-14)
            same(z['jitter'][:,:5],ref['jitter'][:,:5])
            same(z['parameters'],ref['parameters'])
            same(z['hom'],ref['hom'])
            for v in ['width','polarity']:
                same(z[v][:,:5],ref[v][:,:5])
        for i in range(40):
            for t in range(11):
                count=0
                entry=0
                for c in range(2):
                    a=frame(i,0,t,c)
                    b=frame(i,1,t,c)
                    count+=sum(a.get(u)!=b.get(u) for u in a.keys()|b.keys())
                    if t<5:
                        assert a==b
                    if law in ('F','FT') and t==4:
                        o=other(i,0,t,c)
                        entry+=sum(a.get(k)!=o.get(k) for k in a.keys()|o.keys())
                    if law in paired and t<4:
                        assert a==other(i,0,t,c) and b==other(i,1,t,c)
                if law in ('F','FT') and t==4:
                    assert entry==y['entry_changed'][40*j+i] and entry>0
                assert count==y['different_pixels'][40*j+i,t]


def decisions(before,values,model):
    s=cal.scores(values,model)
    rows={k:r for k,r in zip(previous.CLOCKS[:-1],before.T)}
    for k,v in s.items():
        rows[k]=np.where(v<model['thresholds'][k]['cut'],1,2)
    for k in ['edge_best','classic_best']:
        rows[k]=rows[model[k]]
    assert list(rows)==CLOCKS[:-1]
    return np.column_stack(list(rows.values()))


def policies(d,models,fit,prior):
    orig={k:v for k,v in d.items() if k not in ('extra','flat_extra','edge_centers','flat_centers','uniform')}
    for k in ('choices','symmetric'):
        orig[k]=d[k][:,:42]
    first,even,_=previous.policies(orig,models,prior)
    ramp=np.hstack([d['features'],d['extra']])
    flat=np.hstack([d['flat_features'],d['flat_extra']])
    a,b=decisions(first,ramp,fit),decisions(even,flat,fit)
    values=cal.scores(flat,fit,True)
    c=np.column_stack([1+(values[k]>=fit['flat'][k]['cut']) for k in cal.FLAT])
    same(a,d['choices'])
    same(b,d['symmetric'])
    same(c,d['uniform'])
    return a,b,c


def physical(d,clock,take,expected):
    use=(take,clock)
    m=d['mask'][use]
    y=d['truth'][use]
    a=d['policies'][use]
    assert np.isin(y,[0,1]).all() and np.isin(a,[0,1]).all()
    available=(d['cuts'][use]&3)==0
    exits=available[...,::2].any(-1).astype(int)+2*available[...,1::2].any(-1)
    same(m,exits)
    assert d['available'][use].all() and not d['bad_input'][use].any()
    assert ((m&(1<<y))!=0).all() and (m[...,None,None]&(1<<a)).all()
    valid=d['true_paths'][use]
    assert valid.any(-1).all() and not (valid&~available).any()
    s=expected['safety']
    assert s['groups']==len(m) and s['n']==m.size and (m<3).sum()==s['correct']
    assert (m==3).sum()==s['ambiguous'] and s['references']==valid.sum()
    equal(d['max_error'][use].max(),s['max_error'])
    equal((1-s['upper'])**len(m),.05/12)
    assert s['passed'] and s['upper']<.01
    assert not any(s[k] for k in ['wrong','empty','invalid','missing','excluded','lost_groups','removed','outside'])
    delta=d['different_pixels'][take][:,ORDER[clock]].sum(1)
    assert [int(delta.min()),int(delta.max()),int((delta==0).sum())]==[
        expected[k] for k in ['min_different','max_different','identical']]
    assert (y[:,0]!=y[:,1]).sum()==expected['opposite']
    assert (a[:,0]==a[:,1]).all((1,2)).sum()==expected['identical_tables']
    err=a!=y[...,None,None]
    assert (err[:,0]!=err[:,1]).all((1,2)).sum()==expected['exactly_one']
    v=d['target'][use]
    equal(abs(v[:,0]-v[:,1]).max(),expected['ideal_rate_gap'])


def order():
    dp,net='one_guard_dp','one_pair'
    result=[]
    def add(c,m,b,v):
        for pop in ['FD','T']:
            result.append((pop,[c,m],[b,v]))
    add('center8',dp,'paired',dp)
    add('center8',dp,'fisher',dp)
    x='center16'
    for other in ['paired16','center8','aligned_fit','fisher','fisher16','point16','edge_best',
                  'fisher_edge','classic_best']:
        add(x,dp,other,dp)
    add(x,net,x,dp)
    add(x,net,'classic_best','one_blind')
    for c in [x,'fisher16']:
        add(c,'ramp','flat_best','flat')
    add(x,'ramp',x,'flat')
    add('edge_best',dp,'aligned_fit',dp)
    add(x,dp,'center_edge',dp)
    return result


def audit_flat(miss,keep):
    assert keep.sum()==648
    with (ROOT/'flat.csv').open(encoding='utf8',newline='') as f:
        data=list(csv.DictReader(f))
    assert len(data)==172
    checked=set()
    for row in data:
        pop,ramp,flat=[row[k] for k in ['population','ramp','flat']]
        assert ramp in ('center16','fisher16')
        checked.add((pop,ramp,flat))
        def total(index,maker,name):
            return sum(int(miss[k][index][keep,maker.index(name)].sum()) for k in PAIRS[pop])
        u=total(0,CLOCKS,ramp)
        v=total(2,cal.FLAT,flat)
        assert [int(row[k]) for k in ['groups','opportunities','ramp_missed','flat_missed']]==[648,1296,u,v]
        gain=(v-u)/1296.
        lower=float(row['simultaneous_lower_pp'])/100.
        assert gain>lower and abs(172*math.exp(-648*(gain-lower)**2/2)-.05)<1.e-9
        equal(gain,float(row['mean_gain_pp'])/100.)
    assert len(checked)==172


def compare(records,loss,miss,keep,flat):
    assert len(records)==len(order())==36
    for i,(row,(pop,x,y)) in enumerate(zip(records,order())):
        assert (pop,x,y)==(row['cohort'],row['candidate'],row['base'])
        def amount(c,m):
            if c=='flat_best':
                return sum(miss[k][2][keep,cal.FLAT.index(flat)].astype(int) for k in PAIRS[pop])
            a=CLOCKS.index(c)
            if m in ('ramp','flat'):
                return sum(miss[k][int(m=='flat')][keep,a].astype(int) for k in PAIRS[pop])
            return sum(loss[k][keep,a,METHODS.index(m),0].astype(int) for k in PAIRS[pop])
        u,v=amount(*x),amount(*y)
        assert [u.sum(),v.sum()]==row['errors']
        units=2 if x[1]=='ramp' else 4
        assert row['n']==648*units
        delta=v-u
        win,lose=int((delta>0).sum()),int((delta<0).sum())
        assert [win,lose,len(delta)-win-lose]==[row['wins'],row['losses'],row['ties']]
        n=win+lose
        tail=min(1<<n,2*sum(comb(n,z) for z in range(1+min(win,lose))))
        with localcontext() as ctx:
            ctx.prec=18
            assert str(Decimal(tail)/(1<<n))==row['p'] and tail==int(row['tail'])
        unique,freq=np.unique(delta,return_counts=True)
        seed=[451604,i]
        boot=np.random.default_rng(seed).multinomial(648,freq/648,size=20000)
        means=(boot@unique)*(100./units)/648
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
        word=verdict(36)
        assert row['passed']==(word=='lower') and row['worse']==(word=='higher')


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    cal.check()
    fit=cal.model()
    r=verified(ROOT/'results.json',SCORE)
    lock=verified(ROOT/'bound.json',BOUND)
    assert r['bound']==BOUND and r['flat']==lock['flat']==cal.FLAT
    assert r['controllers']==lock['clocks']==CLOCKS and r['methods']==lock['methods']==METHODS
    assert len(lock['sha256'])==78 and len(r['labels'])==4 and r['q_percent']==[0,5]
    for key,h in {**lock['sha256'],**r['labels']}.items():
        verified(ROOT/key,h)
    models=[verified(ROOT.parent/folder/'model.json',lock[tag]) for folder,tag in [('value','pair'),('gain','gate')]]
    with np.load(ROOT/'design.npz') as f:
        g=dict(f)
    same(TIMES,g['stamps'])
    same(ORDER,g['select'])
    keep=g['keep']
    assert (keep.reshape(36,20).sum(1)==18).all()
    loss,miss={},{}
    parts={'all':np.ones(720,dtype=bool),'release':keep}
    total=0
    for k in LAWS:
        with np.load(ROOT/(k+'_potential.npz')) as f,np.load(ROOT/(k+'_labels.npz')) as y:
            d={**dict(f),**dict(y)}
        camera_proof(k,d,g)
        decisions,flat,retrained=policies(d,models,fit,cal.old.model())
        best=1 if k in ('F','FT') else 2
        full=np.column_stack([decisions,np.full(720,best)])
        miss[k]=(decisions!=best,flat!=best,retrained!=best)
        assert (d['truth']==d['truth'][:,:1]).all()
        errors=(d['policies']!=d['truth'][...,None,None]).sum(2,dtype='int8')
        total+=d['policies'].size
        loss[k]=np.stack([errors[np.arange(720),clock] for clock in full.T],axis=1)
        assert (loss[k][full!=best]==1).all()
        for part,take in parts.items():
            s=r['conditions'][k][part]
            for field,table,hit in [('flat',flat,best),('retrained',retrained,best),
                                    ('hits',full,best),('early',full,1)]:
                same((table[take]==hit).sum(0),s[field])
            if k in ('F','FT'):
                change=d['entry_changed'][take]
                assert [change.min(),change.max()]==s['entry_pixels']
            for j,slot in enumerate('NAB'):
                stat=s['clocks'][slot]
                physical(d,j,take,stat)
                if j==best:
                    assert stat['min_different']>0
                else:
                    assert stat['identical']==stat['opposite']==stat['identical_tables']==stat['exactly_one']==sum(take)
                    assert stat['ideal_rate_gap']<1.e-10
        print(k,'audited',flush=True)
        del d
    assert total==3836160
    for part,take in parts.items():
        for name,group in OPS.items():
            errors=sum(loss[k][take] for k in group)
            stat=r['scores'][part][name]
            assert stat['packets']==2*len(errors)*len(group)
            same(errors.sum(0),stat['errors'])
            same(errors.min(0),stat['min_per_group'])
    compare(r['tests'],loss,miss,keep,fit['flat_best'])
    audit_flat(miss,keep)
    flags=dict(optical=True,ambiguity=True,retention=True)
    for name,ids in [('midpoint',[1,2,5,6]),('edge',[7,8]),('controls',range(9,23)),
                     ('learned_decoder',[23,24]),('hybrid',[25,26]),('temporal',range(27,31))]:
        flags[name]=all(r['tests'][j-1]['passed'] for j in ids)
    assert flags==r['flags']
    print(total,'conditional predictions, 12 safeguards, 36 primary and 172 flat comparisons audited.')


if __name__=='__main__':
    main()
