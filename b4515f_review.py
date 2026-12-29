"""Read-only reconstruction of B45.15f. Depends on NumPy and earlier audit code only."""
from pathlib import Path
from decimal import Decimal, localcontext
from math import comb
import json
import numpy as np
import b4515e_review as prior

ROOT = Path(__file__).resolve().parent/'b45'/'speed'
FROZEN = '32436bd3f263a02e21e917df42120abb85ef04727bdf29120ca5d13552df850b'
BOUND = '4b97e67b839714337f48e7c80d3d62a87e006f47c8bd4abc54c2a7cf9d9568bc'
FAMILIES = 'TQRJLBUSX'
ARMS = ['continue','reverse','either','after']
BASES = ['pair','local','guard_dp','anchor','peak','dp32','blind','ignore']
METHODS = [k+'_'+v for k in ARMS for v in BASES]+prior.METHODS
TIME = np.array([-1,-.75,-.5,-.25,0,.75,1.,1.25,2.])
ATOL = 1.e-9
same = np.testing.assert_array_equal
equal = prior.equal


def slopes(t,p,e):
    """Eliminate phase by comparing all lower bounds against all upper bounds."""
    lower=np.full(len(p),-1.70)
    upper=np.full(len(p), 1.70)
    ok=np.ones(len(p),bool)
    for a,u in enumerate(t):
        for b,v in enumerate(t):
            if a==b:
                continue
            gap=(p[:,a]-e[:,a])-(p[:,b]+e[:,b])
            if u==v:
                ok &= gap<=ATOL
            elif u<v:
                upper=np.minimum(upper,gap/(u-v))
            else:
                lower=np.maximum(lower,gap/(u-v))
    return np.column_stack((lower,upper)),ok & (lower<=upper+ATOL)


def angle(t,z):
    p=np.unwrap(np.angle(z),axis=1)
    e=np.arcsin(np.clip(.04/np.maximum(1e-30,np.abs(z)),0,1))
    ok=np.min(np.abs(z),axis=1)>.04+ATOL
    ok &= np.max(1.7*np.diff(t)+e[:,1:]+e[:,:-1],axis=1)<np.pi-ATOL
    return p,e,ok


def rebuild(x,paths):
    n=len(x)
    pos=x[...,0]+1j*x[...,1]
    axis=pos[:,:,1]-pos[:,:,0]
    start=pos[:,:4]
    end=pos[:,1:5]
    straight=np.max(np.abs(start-end),axis=2)<=.08+ATOL
    swapped=np.max(np.abs(start-end[:,:,::-1]),axis=2)<=.08+ATOL
    parity=np.cumprod(1-2*swapped[:,::-1],axis=1)[:,::-1]
    axis[:,:4]*=parity
    t=TIME[:5]
    p,e,ok=angle(t,axis[:,:5])
    ok &= (straight!=swapped).all(axis=1)
    bounds,exists=slopes(t,p,e)
    moving=exists & ((bounds[:,1]<-ATOL)|(bounds[:,0]>ATOL))
    supports=np.zeros((n,24),int)
    # Three families of surviving four-point suffixes, in the original path order.
    for block,skip in enumerate([5,6,7]):
        ix,code=np.where(paths[:,8*block:8*block+8])
        keep=np.arange(9)!=skip
        v=axis[ix][:,keep].copy()
        for j,k in enumerate([4,2,1]):
            v[(code&k)>0,j+5]*=-1
        t=TIME[keep]
        p,e,good=angle(t,v)
        ok[ix[~good]]=False
        for bit,s,offset in [(1,t,0),(2,np.minimum(t,-t),0),(4,t,4)]:
            _,valid=slopes(s[offset:],p[:,offset:],e[:,offset:])
            if bit!=4:
                valid &= moving[ix]
            supports[ix[valid],8*block+code[valid]]+=bit
    supports[~ok]=0
    # Collect the exits, not the number of supporting paths.
    multi=paths[:,::2].any(1)&paths[:,1::2].any(1)
    advice=np.full((n,4),-1,int)
    for j,code in enumerate([1,2,3,4]):
        good=supports & code
        for z in [0,1]:
            choose=multi & good[:,z::2].any(1) & ~good[:,1-z::2].any(1)
            advice[choose,j]=z
    return bounds,moving,ok,supports,advice


def review_arrays(d):
    def flat(name):
        a=d[name]
        return a.reshape(-1,*a.shape[3:])
    paths=(flat('cuts')%4)==0
    z=rebuild(flat('center'),paths)
    equal(z[0],flat('prefix_range'))
    for key,v in zip(['moving','safe','support','advice'],z[1:]):
        same(v,flat(key))
    assert not np.any(z[-2][~paths])
    original=flat('table')
    policies=flat('strategies')
    same(policies[:,32:],original)
    for i in range(32):
        j,k=divmod(i,8)
        expected=original[:,prior.METHODS.index(BASES[k])].copy()
        use=z[-1][:,j]>=0
        expected[use,:]=z[-1][use,j,None]
        same(expected,policies[:,i])


def summary(pieces,record):
    e,w,a,y,s,m,b=[np.concatenate([d[i] for d in pieces]) for i in range(7)]
    n=int(w.sum())
    assert n==record['mass'] and record['safe']==w[s].sum()
    assert record['moving']==w[m].sum() and record['two']==w[b].sum()
    for k,arm in enumerate(ARMS):
        issued=a[:,k]>=0
        assert not (issued & ~b).any()
        assert record['advice'][arm]==dict(issued=w[issued].sum(),incorrect=w[issued & (a[:,k]!=y)].sum())
    for j,name in enumerate(METHODS):
        item=record['methods'][name]
        err=e[:,j]
        z=[int(w[v].sum()) for v in err.T]
        assert [item['honest'],item['inverted']]==z
        assert item['units20']==19*z[0]+z[1]
        equal([(z[0]*(100-q)+z[1]*q)/n for q in [0,1,5,10,25,50]],item['percent'])
        if j<32:
            original=e[:,METHODS.index(BASES[j%8])]
            diff=original.astype(int)-err.astype(int)
            for val,k in [(1,'fixed20'),(-1,'harmed20')]:
                assert 19*w[diff[:,0]==val].sum()+w[diff[:,1]==val].sum()==item[k]


def limit(n,k,upper):
    if k==n:
        assert upper==1.
    else:
        prob=sum(comb(n,j)*upper**j*(1-upper)**(n-j) for j in range(k+1))
        equal(prob,.05/9)


def group_test(samples,idx,info):
    main=idx<4
    method='either_local' if idx in (1,3) else 'either_pair'
    base=['pair','local','after_pair','after_local','pair','after_pair']+['either_'+v for v in BASES[1:7]]
    assert (info['endpoint'],info['method'],info['base'])==('L1' if main else 'QL',method,base[idx])
    boot=np.zeros(20000,dtype=np.int64)
    rng=np.random.default_rng([451564,idx])
    delta=[]
    fixed=harmed=den=0
    for name in ('L' if main else 'QL'):
        e,w=samples[name][:2]
        if main:
            w=(w==9).astype(int)
        z=e[:,METHODS.index(base[idx])].astype(int)-e[:,METHODS.index(method)].astype(int)
        fixed+=int(19*w[z[:,0]==1].sum()+w[z[:,1]==1].sum())
        harmed+=int(19*w[z[:,0]==-1].sum()+w[z[:,1]==-1].sum())
        den+=int(w.sum())
        d=(w*(19*z[:,0]+z[:,1])).reshape(576,-1).sum(1)
        values,tally=np.unique(d,return_counts=True)
        draw=rng.multinomial(576,tally/576,len(boot))
        boot+=(draw*values).sum(1)
        delta.extend(d.tolist())
    assert (fixed,harmed,den)==(info['fixed20'],info['harmed20'],info['mass'])
    wins,losses=sum(v>0 for v in delta),sum(v<0 for v in delta)
    n=wins+losses
    assert (wins,losses,len(delta)-n)==(info['wins'],info['losses'],info['ties'])
    tail=sum(comb(n,j) for j in range(n+1) if abs(2*j-n)>=abs(wins-losses))
    with localcontext() as context:
        context.prec=18
        assert info['p']==str(Decimal(tail)/Decimal(2**n))
    assert info['tail']==str(tail)
    ci=np.percentile(5*boot/den,[2.5,97.5])
    equal(ci,info['ci_points'])
    equal(5*sum(delta)/den,info['gain_points'])
    assert info['passed']==bool(sum(delta)>0 and wins>losses and 240*tail<2**n and ci[0]>0)


def one_law(law,grid,fitted,gate,source):
    with np.load(ROOT/f'{law}_potential.npz') as f,np.load(ROOT/f'{law}_labels.npz') as y:
        d={**dict(f),**dict(y)}
    gap=prior.reimplement(d,fitted,gate)
    review_arrays(d)
    for name in ('seed','keep'):
        same(grid[law+'_'+name],d[name])
    keep=d['keep']
    assert (keep.reshape(32,20).sum(1)==18).all()
    codes=grid[law+'_patterns']
    bits=np.array([[(int(v)>>j)&1 for j in range(4)] for v in codes])
    pos=np.argmax(abs(d['reading'][...,5:,8]),axis=3)
    same(pos,d['address'])
    bit=bits[np.arange(len(codes))[None,:,None],pos]
    same(bit,d['reply'])
    ordered=np.take_along_axis(d['strategies'],bit[...,None,None]^np.arange(2),-1)
    same(ordered,d['decisions'])
    assert np.isin(d['truth'],[0,1]).all() and np.isin(ordered,[0,1]).all()
    if law in 'TQ':
        for k in ['strategies','advice','support','accept','moments','choice','address','reading','center']:
            same(d[k],d[k][:,::-1,::-1])
        for k in ['truth','reply']:
            assert (d[k]!=d[k][:,::-1,::-1]).all()
    valid=d['cuts']%4==0
    exits=valid[...,::2].any(-1).astype(int)+2*valid[...,1::2].any(-1)
    same(exits,d['mask'])
    assert ((exits & (1<<d['truth']))!=0).all()
    assert (exits[...,None,None] & (1<<ordered)).all()
    assert d['true_paths'].any(-1).all() and not (d['true_paths'] & ~valid).any()
    assert not d['bad_input'].any() and d['available'].all()
    err=ordered!=d['truth'][...,None,None]
    k=bits.sum(-1)
    world=err.shape[2]
    bins=np.bincount(k)
    strata=3 if world==2 else 2
    mass=np.array([72//(strata*bins[v]*world) if v<strata else 0 for v in k])
    assert mass.sum()*world==72
    def extract(take,selected):
        return (err[take].reshape(-1,len(METHODS),2),
                np.broadcast_to(selected[None,:,None],exits[take].shape).flatten(),
                d['advice'][take].reshape(-1,4),d['truth'][take].ravel(),d['safe'][take].ravel(),
                d['moving'][take].ravel(),(exits[take]==3).ravel())
    saved={}
    for key,take in [('all',np.ones(640,bool)),('release',keep)]:
        block=source[key]
        s=block['safety']
        m=exits[take]
        assert len(m)==s['groups']
        assert [m.size,int((m<3).sum()),int((m==3).sum()),int(d['true_paths'][take].sum())]==[
            s[v] for v in ('n','correct','ambiguous','references')]
        assert all(s[v]==0 for v in ('wrong','empty','invalid','missing','excluded','lost_groups','removed','outside'))
        limit(len(m),0,s['upper'])
        assert s['passed'] and s['upper']<.01
        equal(d['max_error'][take].max(),s['max_error'])
        for i,arm in enumerate(ARMS):
            item=block['bad_advice'][arm]
            a=d['advice'][take,...,i]
            bad=(a>=0)&(a!=d['truth'][take])
            n=bad.reshape(len(m),-1).any(1).sum()
            assert item['groups']==n and item['packets']==bad.sum()
            limit(len(m),int(n),item['upper'])
        for j in np.unique(k):
            summary([extract(take,(k==j).astype(int))],block['flips'][str(j)])
            if j==2:
                assert (err[take][:,k==2].sum((1,2,4))==12).all()
        saved[key]=extract(take,mass)
    return saved,gap


def gates(result):
    specs={'relative':[], 'absolute':[]}
    for law in FAMILIES:
        for k in ([0,1,2] if law in 'TQ' else [0,1]):
            for p in ['pair','local']:
                specs['relative'].append((law,k,'either_'+p,p))
            if k!=1:
                specs['absolute'].append((law,k,'either_pair','anchor' if k else 'ignore'))
    for kind,items in specs.items():
        assert len(result[kind])==len(items)
        for (law,k,test,ref),row in zip(items,result[kind]):
            assert (row['law'],row['count'],row['method'],row['base'])==(law,k,test,ref)
            errors=result['scores'][law]['release']['flips'][str(k)]['methods']
            change=errors[test]['percent'][2]-errors[ref]['percent'][2]
            equal(change,row['extra_points'])
            assert row['passed']==(change<=.1+1.e-12)
    cmp=[t['passed'] for t in result['contrasts']]
    flags=dict(motion=all(cmp[:2]),history=all(cmp[i] for i in [2,3,5]),learned=all(cmp[6:]),
               all_comparisons=all(cmp),retention=True,
               correct_advice=not any(t['release']['bad_advice']['either']['packets'] for t in result['scores'].values()))
    flags.update({k:all(q['passed'] for q in result[k]) for k in specs})
    assert flags==result['flags'] and result['replace']==all(flags.values())


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    check=prior.prev.check
    check(ROOT/'results.json',FROZEN)
    r=json.loads((ROOT/'results.json').read_bytes())
    check(ROOT/'bound.json',BOUND)
    assert r['bound']==BOUND
    lock=json.loads((ROOT/'bound.json').read_bytes())
    assert len(lock['sha256'])==82 and len(r['labels'])==9 and lock['tolerance']==ATOL
    for k,h in {**lock['sha256'],**r['labels']}.items():
        check(ROOT/k,h)
    assert lock['methods']==r['methods']==METHODS and r['q_percent']==[0,1,5,10,25,50]
    assert lock['pair']==prior.FIT_DIGEST
    check(prior.ROOT/'model.json',lock['pair'])
    check(prior.prev.ROOT/'model.json',lock['gate'])
    fitted=json.loads((prior.ROOT/'model.json').read_bytes())
    gate=json.loads((prior.prev.ROOT/'model.json').read_bytes())
    with np.load(ROOT/'design.npz') as f:
        grid=dict(f)
    same(grid['time'],TIME)
    ids=np.concatenate([grid[k+'_seed'] for k in FAMILIES])
    assert len(np.unique(ids))==len(ids)==5760
    for source in (prior.prev.ROOT,prior.ROOT):
        with np.load(source/'design.npz') as f:
            for k in f:
                if k.endswith('seed'):
                    assert not np.intersect1d(ids,f[k]).size
    groups={'all':{},'release':{}}
    worst=0.
    total=np.zeros(4,dtype=int)
    for law in FAMILIES:
        cases,gap=one_law(law,grid,fitted,gate,r['scores'][law])
        worst=max(worst,gap)
        for key in groups:
            groups[key][law]=cases[key]
        stats=r['scores'][law]['release']['safety']
        total+=[stats[k] for k in ['n','correct','ambiguous','references']]
    for key in groups:
        for cohort in ['QL','TRJ','BUSX']:
            target=r['endpoints'][cohort+'_'+key]
            assert target['groups']==len(cohort)*(576 if key=='release' else 640)
            summary([groups[key][k] for k in cohort],target)
    assert len(r['contrasts'])==12
    for j,row in enumerate(r['contrasts']):
        group_test(groups['release'],j,row)
    gates(r)
    assert sum(len(row[0]) for row in groups['all'].values())*len(METHODS)*2==7983360
    print('All conditional decisions verified. Maximum moment difference',worst)
    print('Released, unique, ambiguous, true paths',*total)
    print('Checks',r['flags'],'Replace',r['replace'])


if __name__=='__main__':
    main()
