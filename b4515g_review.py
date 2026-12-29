"""Read-only reconstruction of B45.15g. Depends on NumPy and earlier audit code only."""
from pathlib import Path
from decimal import Decimal, localcontext
from math import comb
import json
import numpy as np
import b4515e_review as prior
import b4515f_review as fixed

ROOT = Path(__file__).resolve().parent/'b45'/'turncount'
FROZEN = 'b003c268e31b4da413272a1a9545d9c0f5c34add3f1026baf163f771e0a6c7ae'
BOUND = 'd06bffe6f488b036704905e775bf116b3b05ec065edd259d4b5bb5223eb4fa97'
FAMILIES = 'TQRJLBUSXW'
ARMS = ['zero','one','two','free','post','agree']
BASES = ['pair','local','guard_dp','anchor','peak','dp32','blind','ignore']
METHODS = [k+'_'+v for k in ARMS for v in BASES]+fixed.METHODS
TIME = np.array([-1,-.75,-.5,-.25,0,.75,1.,1.25,2.])
ATOL = 1.e-9
same = np.testing.assert_array_equal
equal = prior.equal


def intervals(t,p,e):
    """Every pair must admit a cumulative displacement. No forward interval updates."""
    lower,upper=p-e,p+e
    i,j=np.triu_indices(len(t),1)
    down=lower[:,i]-upper[:,j]
    up=lower[:,j]-upper[:,i]
    h=np.diff(t)*1.70
    free=(np.maximum(down,up)<=1.70*(t[j]-t[i])+1.e-9).all(1)
    minimum=np.full(len(p),7,dtype=int)
    for change in range(3 if len(t)>4 else 2):
        for path in range(1<<len(h)):
            # Consecutive differences give a binary word of sign changes.
            if ((path^(path>>1)) & ((1<<(len(h)-1))-1)).bit_count()!=change:
                continue
            use=np.flatnonzero((minimum>change)&free)
            if not len(use):
                break
            fall=np.array([bool(path&(1<<k)) for k in range(len(h))])
            neg=np.r_[0.,np.cumsum(h*fall)]
            pos=np.r_[0.,np.cumsum(h*(~fall))]
            passable=(down[use]<=neg[j]-neg[i]+1.e-9).all(axis=1)
            passable &= (up[use]<=pos[j]-pos[i]+1.e-9).all(axis=1)
            minimum[use[passable]]=change
    return minimum,free


def review_arrays(d):
    fixed.review_arrays(d)
    def flat(name):
        a=d[name]
        return a.reshape(-1,*a.shape[3:])
    x=flat('center')
    z=(x[:,:,1,0]-x[:,:,0,0])+1j*(x[:,:,1,1]-x[:,:,0,1])
    active=flat('safe')
    for j in range(3,-1,-1):
        flip=(z[:,j]*np.conj(z[:,j+1])).real<0
        z[flip,j]*=-1
    valid=flat('cuts')%4==0
    expected=np.zeros_like(valid,dtype='u1')
    for k in range(3):
        use=np.arange(9)!=5+k
        t=TIME[use]
        row,c=np.nonzero(valid[:,8*k:8*k+8]&active[:,None])
        axis=z[row][:,use]
        for j in range(3):
            axis[(c&(1<<j))>0,7-j]*=-1
        p=np.unwrap(np.angle(axis),axis=1)
        e=np.arcsin(.04/np.abs(axis))
        minimum,free=intervals(t,p,e)
        post,_=intervals(t[4:],p[:,4:],e[:,4:])
        item=np.select([minimum==0,minimum==1,minimum==2,free],[15,14,12,8],0)
        expected[row,8*k+c]=item+16*(post<2)
    same(flat('angular'),expected)
    mask=flat('mask')
    vote=np.full((len(x),6),-1,'i1')
    for j in range(5):
        feasible=(expected&(1<<j))!=0
        for exit_id in range(2):
            unique=feasible[:,exit_id::2].any(1)&~feasible[:,1-exit_id::2].any(1)
            vote[unique&(mask==3),j]=exit_id
    vote[:,5]=vote[:,1]
    vote[vote[:,1]!=flat('advice')[:,2],5]=-1
    same(vote,flat('replies'))
    table=flat('policies')
    original=flat('strategies')
    same(table[:,48:],original)
    for j in range(48):
        arm,b=divmod(j,8)
        v=original[:,fixed.METHODS.index(BASES[b])].copy()
        for exit_id in range(2):
            v[vote[:,arm]==exit_id]=exit_id
        same(v,table[:,j])


def check_support(d,take,record):
    eligible=d['safe'][take]
    truth=d['true_paths'][take]
    intended=d['intended'][take]
    for j,name in enumerate(ARMS[:5]):
        allowed=(d['angular'][take]&(1<<j))>0
        outside=truth&~allowed&eligible[...,None]
        missed=eligible&((allowed&truth).sum(-1)==0)
        z=allowed[...,::2].any(-1).astype(int)+allowed[...,1::2].any(-1).astype(int)
        stats=record[name]
        assert [eligible.sum(),truth[eligible].sum(),outside.sum(),outside[intended].sum(),
                missed.sum(),missed.any((1,2)).sum(),(z==2).sum(),(z[eligible]==0).sum()]==[
                stats[k] for k in ('safe','eligible_paths','unsupported','unsupported_intended',
                                  'no_true_path','no_true_groups','both','neither')]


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
        if j<48:
            original=e[:,METHODS.index(BASES[j%8])]
            diff=original.astype(int)-err.astype(int)
            for val,k in [(1,'fixed20'),(-1,'harmed20')]:
                assert 19*w[diff[:,0]==val].sum()+w[diff[:,1]==val].sum()==item[k]


def limit(n,k,upper):
    if k==n:
        assert upper==1.
    else:
        prob=sum(comb(n,j)*upper**j*(1-upper)**(n-j) for j in range(k+1))
        equal(prob,.05/10)


def group_test(samples,idx,info):
    main=idx<4
    endpoint=['L1']*4+['JBS']*2+['QL']*7+['W']*3
    method='one_local' if idx in (1,5) else {13:'two_pair',14:'two_local'}.get(idx,'one_pair')
    base=['pair','local','free_pair','post_pair','either_pair','either_local','pair']
    base+=['one_'+v for v in BASES[1:7]]+['one_pair','one_local','pair']
    assert (info['endpoint'],info['method'],info['base'])==(endpoint[idx],method,base[idx])
    boot=np.zeros(20000,dtype=np.int64)
    rng=np.random.default_rng([451574,idx])
    delta=[]
    fixed=harmed=den=0
    for name in ('L' if main else endpoint[idx]):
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
    assert info['passed']==bool(sum(delta)>0 and wins>losses and 320*tail<2**n and ci[0]>0)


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
    ordered=np.take_along_axis(d['policies'],bit[...,None,None]^np.arange(2),-1)
    same(ordered,d['decisions'])
    assert np.isin(d['truth'],[0,1]).all() and np.isin(ordered,[0,1]).all()
    if law in 'TQ':
        for k in ['policies','replies','angular','strategies','advice','support','accept','moments','choice','address','reading','center']:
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
                d['replies'][take].reshape(-1,6),d['truth'][take].ravel(),d['safe'][take].ravel(),
                d['moving'][take].ravel(),(exits[take]==3).ravel())
    saved={}
    for key,take in [('all',np.ones(640,bool)),('release',keep)]:
        block=source[key]
        s=block['safety']
        check_support(d,take,block['support'])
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
            a=d['replies'][take,...,i]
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
                specs['relative'].append((law,k,'one_'+p,p))
            if k!=1:
                specs['absolute'].append((law,k,'one_pair','anchor' if k else 'ignore'))
    for kind,items in specs.items():
        assert len(result[kind])==len(items)
        for (law,k,test,ref),row in zip(items,result[kind]):
            assert (row['law'],row['count'],row['method'],row['base'])==(law,k,test,ref)
            errors=result['scores'][law]['release']['flips'][str(k)]['methods']
            change=errors[test]['percent'][2]-errors[ref]['percent'][2]
            equal(change,row['extra_points'])
            assert row['passed']==(change<=.1+1.e-12)
    cmp=[t['passed'] for t in result['contrasts']]
    flags=dict(correction=all(cmp[i] for i in [0,1,4,5]),time_structure=all(cmp[2:4]),
               learned=all(cmp[7:13]),stress=all(cmp[13:15]),required=all(cmp[:13]+cmp[15:]),retention=True,
               correct_advice=not any(t['release']['bad_advice']['one']['packets'] for t in result['scores'].values()))
    flags.update({k:all(q['passed'] for q in result[k]) for k in specs})
    expected=all(flags[k] for k in ['required','relative','absolute','correct_advice','retention'])
    assert flags==result['flags'] and result['replace']==expected


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    check=prior.prev.check
    check(ROOT/'results.json',FROZEN)
    r=json.loads((ROOT/'results.json').read_bytes())
    check(ROOT/'bound.json',BOUND)
    assert r['bound']==BOUND
    lock=json.loads((ROOT/'bound.json').read_bytes())
    assert len(lock['sha256'])==91 and len(r['labels'])==10 and lock['tolerance']==ATOL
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
    assert len(np.unique(ids))==len(ids)==6400
    for source in (prior.prev.ROOT,prior.ROOT,fixed.ROOT):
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
        for cohort in ['QL','JBS','TRUX','W']:
            target=r['endpoints'][cohort+'_'+key]
            assert target['groups']==len(cohort)*(576 if key=='release' else 640)
            summary([groups[key][k] for k in cohort],target)
    assert len(r['contrasts'])==16
    for j,row in enumerate(r['contrasts']):
        group_test(groups['release'],j,row)
    gates(r)
    assert sum(len(row[0]) for row in groups['all'].values())*len(METHODS)*2==14776320
    print('All conditional decisions verified. Maximum moment difference',worst)
    print('Released, unique, ambiguous, true paths',*total)
    print('Checks',r['flags'],'Replace',r['replace'])


if __name__=='__main__':
    main()
