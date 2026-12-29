"""Verify archived B45.15i exposures, policies, both comparison lists and safeguards with NumPy."""
from pathlib import Path
from hashlib import sha256
from decimal import Decimal,localcontext
from math import comb
import json
import numpy as np
import b4515h_review as old
import b4515i_calcheck as cal

ROOT=Path(__file__).resolve().parent/'b45'/'onset'
SCORE='65410d924578c754cf7e83e61a22e167d2cbf311626961bdcf327593b9f18538'
BOUND='61987765eae34c967b67c35d903d9c50c31f9a2eaa99681ec20008f1be83c399'
EXT='bab3fe145d0c8e9d7f4e3122214b990cd853791ddc38a1c5911642ed1651c9fd'
CLOCKS=old.CLOCKS[:-1]+cal.TABLE+['absbest','classic','oracle']
METHODS=old.METHODS
TIMES,ORDER=old.TIMES,old.ORDER
same=np.testing.assert_array_equal
equal=cal.close
LAWS=['E','F','D','Z','FT','DT']
PAIRS={'ED':['E','D'],'FD':['F','D'],'T':['FT','DT'],'EZ':['E','Z']}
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
        paired={'Z':'E','F':'D','FT':'DT'}
        if law in paired:
            ref,other=inputs(paired[law])
            equal(z['actual'][:,:,:5],ref['actual'][:,:,:5],1.e-14)
            same(z['jitter'][:,:5],ref['jitter'][:,:5])
            same(z['parameters'],ref['parameters'])
            if law=='Z':
                same(z['flat'],ref['flat'])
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
                    if law in paired and t<(5 if law=='Z' else 4):
                        assert a==other(i,0,t,c) and b==other(i,1,t,c)
                if law in ('F','FT') and t==4:
                    assert entry==y['entry_changed'][40*j+i] and entry>0
                assert count==y['different_pixels'][40*j+i,t]


def actions(x,model):
    rows=cal.values(x,model)
    base=[1+(abs(x[:,0])>=.4)]
    base.extend([np.full(len(x),j) for j in range(3)])
    base.extend(1+(abs(x[:,j])>=.4) for j in range(1,11))
    for tag in CLOCKS[14:-1]:
        name=model[tag] if tag in ('classic','absbest') else tag
        base.append(np.where(rows[name]<model['thresholds'][name]['cut'],1,2))
    return np.column_stack(base)


def policies(d,models,fit):
    packet={k:v for k,v in d.items() if k not in ['features','flat_features','entry_changed',
                                                    'choices','symmetric','inverted']}
    packet['choices']=d['choices'][:,None,:14].repeat(2,axis=1)
    old.recalc(packet,*models)
    x=d['features']
    equal(d['speeds'][:,0],x[:,:11])
    p=d['center'][:,0,0,:5,1]-d['center'][:,0,0,:5,0]
    arg=np.unwrap(np.angle((p[:,:,0]+1j*p[:,:,1])**2),axis=1)/2
    linear=np.linalg.lstsq(np.column_stack([TIMES[:4],np.ones(4)]),arg[:,:4].T,rcond=None)[0]
    equal(linear[0],x[:,11])
    equal(arg[:,4]-linear[1],x[:,12])
    mirrored=x*np.r_[np.full(10,-1.),np.ones(3)]
    v=actions(x,fit)
    f=actions(d['flat_features'],fit)
    reverse=actions(mirrored,fit)
    same(v,d['choices'])
    same(f,d['symmetric'])
    same(reverse,d['inverted'])
    return v,f,reverse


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
    equal((1-s['upper'])**len(m),.05/18)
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
    pops=['ED','FD','T']
    dp,net='one_guard_dp','one_pair'
    result=[]
    def add(clock,method,c,m,groups=pops):
        for k in groups:
            result.append((k,[clock,method],[c,m]))
    for q in ['learned','abs_fit']:
        add(q,dp,'absbest',dp,pops[:1])
    for q in ['classic','fisher','point','abs_fit']:
        add('paired',dp,q,dp)
    add('paired',net,'paired',dp)
    add('paired',dp,'position',dp,pops[1:])
    add('paired','ramp','paired','flat',pops[1:])
    x='aligned_fit'
    add('paired',net,'classic',dp)
    for q in ['fisher','abs_fit','paired','aligned_clip','position']:
        add(x,dp,q,dp)
    add(x,'ramp',x,'flat',pops[1:])
    add(x,net,x,dp)
    add(x,net,'fisher',dp)
    add(x,dp,'fisher','one_blind')
    return result


def compare(records,labels,loss,miss,keep):
    assert len(records)==len(order())==len(labels)==50
    for i,(row,(pop,x,y)) in enumerate(zip(records,order())):
        assert (pop,x,y)==(row['cohort'],row['candidate'],row['base'])
        def amount(c,m):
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
        seed=[451594,i] if i<24 else [451595,i-24]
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
        word=verdict(24 if i<24 else 50)
        assert row['passed']==(word=='lower') and row['worse']==(word=='higher')
        assert labels[i]==verdict(50)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    cal.check()
    fit=cal.model()
    r=verified(ROOT/'results.json',SCORE)
    lock=verified(ROOT/'bound.json',BOUND)
    plus=verified(ROOT/'extension.json',EXT)
    assert r['bound']==BOUND and plus['source']==SCORE and plus['calibration']==cal.CAL
    assert r['controllers']==lock['clocks']==CLOCKS and r['methods']==lock['methods']==METHODS
    assert len(lock['sha256'])==116 and len(r['labels'])==6 and r['q_percent']==[0,5]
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
        decisions,flat,reverse=policies(d,models,fit)
        if k=='E':
            common=decisions,flat,reverse
        if k=='Z':
            for a,b in zip(common,[decisions,flat,reverse]):
                same(a,b)
        best=1 if k in ('E','F','FT') else 2
        full=np.column_stack([decisions,np.full(720,best)])
        miss[k]=(decisions!=best,flat!=best)
        assert (d['truth']==d['truth'][:,:1]).all()
        errors=(d['policies']!=d['truth'][...,None,None]).sum(2,dtype='int8')
        total+=d['policies'].size
        loss[k]=np.stack([errors[np.arange(720),clock] for clock in full.T],axis=1)
        assert (loss[k][full!=best]==1).all()
        for part,take in parts.items():
            s=r['conditions'][k][part]
            for field,table,hit in [('flat',flat,best),('reversed',reverse,best),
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
    assert total==5754240
    for part,take in parts.items():
        for name,group in OPS.items():
            errors=sum(loss[k][take] for k in group)
            stat=r['scores'][part][name]
            assert stat['packets']==2*len(errors)*len(group)
            same(errors.sum(0),stat['errors'])
            same(errors.min(0),stat['min_per_group'])
            if name=='EZ':
                assert (errors[:,:-1]>=1).all()
    compare(r['tests']+plus['secondary'],plus['joint'],loss,miss,keep)
    expect=dict(optical=True,ambiguity=True,retention=True,no_cue_floor=True)
    for label,low,high in [('old',0,1),('calibrated',1,2),('scheduling',2,8),('pairing',8,11),
                           ('over_abs_fit',11,14),('decoding',14,17),('position',17,19),
                           ('temporal',19,21),('combined',21,24)]:
        expect[label]=all(t['passed'] for t in r['tests'][low:high])
    assert expect==r['flags']
    print(total,'conditional predictions, 18 safeguards, 24 primary and 26 secondary comparisons passed audit.')


if __name__=='__main__':
    main()
