"""NumPy-only audit of identical observations, causal schedules, decisions and paired tests."""
from pathlib import Path
from hashlib import sha256
from decimal import Decimal,localcontext
from math import comb
from contextlib import ExitStack
from unittest.mock import patch
import json
import numpy as np
import b4515g_review as previous

ROOT=Path(__file__).resolve().parent/'b45'/'sampling'
SCORE='bb2af8b0f3432000ced755d709574a2ee84117151fa89cb395ddd41adb1ea6cd'
BOUND='f855937ed42c0554921e373fbdbf2fe3ee5610b86ce39ee5a76c87c64dc15d0b'
TIMES=np.array([-8,-6,-4,-2,0,6,8,10,16,3,13])/8
ORDER=[[0,1,2,3,4,5,6,7,8],[0,1,2,3,4,9,5,7,8],[0,1,2,3,4,5,7,10,8]]
CLOCKS=['learned','N','A','B','linear','root','square','trim','clip','half','soft','strong',
        'median','secant','oracle']
METHODS=previous.METHODS
same=np.testing.assert_array_equal
equal=previous.equal


def read(k):
    return json.loads((ROOT/k).read_bytes())


def verify(name,expected):
    assert sha256(name.read_bytes()).hexdigest()==expected

def camera_proof(law,y,grid):
    # Compare sparse pixels frame by frame, without using the renderer's dense representation.
    for j in range(16):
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
        if law=='Z':
            ref,other=inputs('E')
            same(z['hom'],ref['hom'])
            for v in ['width','polarity']:
                same(z[v][:,:5],ref[v][:,:5])
        for i in range(40):
            for t in range(11):
                count=0
                for c in range(2):
                    a=frame(i,0,t,c)
                    b=frame(i,1,t,c)
                    count+=sum(a.get(u)!=b.get(u) for u in a.keys()|b.keys())
                    if law=='Z' and t<5:
                        assert a==other(i,0,t,c) and b==other(i,1,t,c)
                assert count==y['different_pixels'][40*j+i,t]


def recalc(d,fitted,gate):
    previous.prior.reimplement(d,fitted,gate)
    for k,index in enumerate(ORDER):
        data={key:v[:,k:k+1] for key,v in d.items() if key not in ('speeds','choices','different_pixels')}
        with ExitStack() as stack:
            for module in (previous,previous.fixed):
                stack.enter_context(patch.object(module,'TIME',TIMES[index]))
            previous.review_arrays(data)
    for name in ('center','reading'):
        q=d[name]
        for j in [1,2]:
            same(q[:,0,:,:5],q[:,j,:,:5])
    z=d['reading'][:,0,:,4]
    pos=d['center'][:,0,:,3:5]
    connector=pos[:,:,:,1]-pos[:,:,:,0]
    complex_axis=connector[...,0]+1j*connector[...,1]
    relative=complex_axis[...,1]/complex_axis[...,0]
    secant=2*np.angle(relative**2)
    estimates=np.concatenate([z[...,8:],z[...,:8],np.median(z[...,:8],axis=-1,keepdims=True),
                              secant[...,None]],axis=-1)
    equal(estimates,d['speeds'])
    address=abs(d['reading'][...,5:,8]).argmax(-1)
    same(address,d['address'])
    choices=[]
    for i in range(len(CLOCKS)-1):
        if i in (1,2,3):
            seq=np.full(z.shape[:2],i-1)
        else:
            seq=np.where(abs(estimates[...,i-3 if i else 0])<.40,1,2)
        choices.append(seq)
    choice=np.stack(choices,axis=2)
    same(choice,d['choices'])
    same(choice[:,0],choice[:,1])
    return choice[:,0]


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
    equal((1-s['upper'])**len(m),.05/9)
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


def compare(errors,idx,record):
    method='local' if idx<13 else 'pair'
    base=[(z,method) for z in CLOCKS[1:14]]+[(z,method) for z in 'NAB']
    base+=[('learned',k) for k in ('local','guard_dp','peak','anchor','dp32')]
    assert record['candidate']==['learned',method] and record['base']==list(base[idx])
    def wrong(c,m):
        return errors[:,CLOCKS.index(c),METHODS.index(m),0]
    delta=wrong(*base[idx])-wrong('learned',method)
    win,loss=int((delta>0).sum()),int((delta<0).sum())
    n=win+loss
    assert (win,loss,len(delta)-n)==(record['wins'],record['losses'],record['ties'])
    k=sum(comb(n,j) for j in range(n+1) if abs(n-2*j)>=abs(win-loss))
    with localcontext() as context:
        context.prec=18
        assert str(Decimal(k)/Decimal(2**n))==record['p']
    assert k==int(record['tail'])
    values,freq=np.unique(delta,return_counts=True)
    boot=np.random.default_rng([451584,idx]).multinomial(576,freq/576,size=20000)
    ci=np.percentile((boot*values).sum(1)*25/576,[2.5,97.5])
    equal(record['ci_points'],ci)
    equal(record['gain_points'],25*delta.mean())
    assert bool(delta.sum()>0 and win>loss and 420*k<2**n and ci.min()>0)==record['passed']


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    verify(ROOT/'results.json',SCORE)
    verify(ROOT/'bound.json',BOUND)
    r=read('results.json')
    lock=read('bound.json')
    assert r['bound']==BOUND and r['controllers']==lock['clocks']==CLOCKS
    assert lock['methods']==r['methods']==METHODS and r['q_percent']==[0,5]
    assert len(lock['sha256'])==52 and len(r['labels'])==3 and lock['threshold']==.4
    for item,sig in {**lock['sha256'],**r['labels']}.items():
        verify(ROOT/item,sig)
    models=[]
    for folder,key in [('value','pair'),('gain','gate')]:
        file=ROOT.parent/folder/'model.json'
        verify(file,lock[key])
        models.append(json.loads(file.read_bytes()))
    with np.load(ROOT/'design.npz') as f:
        g=dict(f)
    same(TIMES,g['stamps'])
    same(ORDER,g['select'])
    keep=g['keep']
    assert (keep.reshape(32,20).sum(1)==18).all() and len(np.unique(g['seed']))==640
    mistakes={}
    common=None
    total=0
    for k in 'EDZ':
        with np.load(ROOT/(k+'_potential.npz')) as f,np.load(ROOT/(k+'_labels.npz')) as y:
            d={**dict(f),**dict(y)}
        camera_proof(k,d,g)
        choice=recalc(d,*models)
        if k=='E':
            common=choice
        if k=='Z':
            same(common,choice)
        hit=1 if k=='E' else 2
        full=np.column_stack([choice,np.full(640,hit)])
        assert (d['truth']==d['truth'][:,:1]).all()
        bank=d['policies']!=d['truth'][...,None,None]
        total+=bank.size
        counts=np.stack([bank[np.arange(640),a].sum(axis=1) for a in full.T],axis=1)
        mistakes[k]=counts
        for part,take in [('all',np.ones(640,bool)),('release',keep)]:
            stat=r['conditions'][k][part]
            same((full[take]==hit).sum(0),stat['hits'])
            same((full[take]==1).sum(0),stat['early'])
            for j,name in enumerate('NAB'):
                s=stat['clocks'][name]
                physical(d,j,take,s)
                if j==hit:
                    assert s['min_different']>0
                else:
                    assert s['identical']==s['opposite']==s['identical_tables']==s['exactly_one']==take.sum()
                    assert s['ideal_rate_gap']<1.e-10
    assert total==2557440
    for part,take in [('all',np.ones(640,bool)),('release',keep)]:
        for keys in ['E','D','Z','ED','EZ']:
            e=sum(mistakes[k][take] for k in keys)
            s=r['scores'][part][keys]
            assert s['packets']==2*len(e)*len(keys)
            same(e.sum(0),s['errors'])
            same(e.min(0),s['min_per_group'])
            if keys=='EZ':
                assert (e[:,:-1]>=1).all()
    ed=(mistakes['E']+mistakes['D'])[keep]
    assert len(r['tests'])==21
    for i,row in enumerate(r['tests']):
        compare(ed,i,row)
    passed=[test['passed'] for test in r['tests']]
    expect=dict(optical=True,ambiguity=True,retention=True,no_cue_floor=True,local_timing=all(passed[:3]),
                classical_timing=all(passed[3:13]),pair_timing=all(passed[13:16]),learned_decoder=all(passed[16:]))
    assert r['flags']==expect
    print(total,'conditional outputs, 21 paired tests, 9 safeguards and both ambiguity checks verified')
    print('ED, EZ errors under learned timing with pair and local')
    for k in ['ED','EZ']:
        a=r['scores']['release'][k]
        print(k,a['packets'],[a['errors'][0][METHODS.index(m)] for m in ['pair','local']])


if __name__=='__main__':
    main()
