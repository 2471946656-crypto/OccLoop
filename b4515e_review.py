"""Read-only B45.15e numerical replication. NumPy plus the earlier feature audit only."""
from decimal import Decimal, localcontext
from math import comb
import json
from pathlib import Path
import numpy as np
import b4515d_review as prev
ROOT = Path(__file__).resolve().parent/'b45'/'value'
BOUND_SCORE = '47f63dc319b14a9567eb6c0581d5c500ed1dc6c3ce0f698e328a42b344e1deed'
FIT_DIGEST = 'fbfd9f987d9a1935bf8b73b24fc514e2d60d569356cd3eaabc60c1b9c6bfddbd'

def audit_fit(model):
    with np.load(prev.ROOT/'design.npz') as f:
        split = dict(f)
    dev = json.loads((prev.ROOT/'model.json').read_bytes())
    prev.check(prev.ROOT/'model.json', model['prior'])
    prev.tables('fit', dev['fit_labels'], model['fit_manifest'])
    tables = []
    for law in 'TRJ':
        d, k, w = prev.cases('fit',law,split)
        f, _, _, passive, _ = prev.rebuild(d)
        okay = d['mask'].ravel()==3
        take = okay & (w.ravel()>0)
        err = (passive != d['truth'].ravel()).astype(int)
        signal = d['reply'].ravel()
        targets = np.column_stack([1-err, err == signal])
        tables.append((f[take], targets[take], w.ravel()[take]))
    assert model['included']==[len(z[0]) for z in tables]
    assert model['ridge']==.01 and model['q']==.05 and model['features']==dev['features']
    x,y,w = [np.vstack(items) if idx<2 else np.concatenate(items) for idx,items in enumerate(zip(*tables))]
    largest = 0.
    for m,n in [('full',35), ('static',19)]:
        z = x[:,:n]
        rec=model[m]
        a = np.average(z,axis=0,weights=w)
        s = np.sqrt(np.average((z-a)**2,axis=0,weights=w))
        s[s <= 1e-8] = 1.
        np.testing.assert_allclose(a,rec['mean'],atol=3e-12,rtol=0)
        np.testing.assert_allclose(s,rec['scale'],atol=3e-12,rtol=0)
        b = np.column_stack([rec[t]['coef'] for t in ('fixed','follow')])
        vals = np.column_stack([np.ones(len(x)),(z-a)/s])
        resid = .5+.5*np.tanh((vals@b)*.5) - y
        grad = vals.T @ (resid*w[:,None])/w.sum()
        grad[1:,:] += .01*b[1:]
        largest=max(largest,float(abs(grad).max()))
    assert largest<1.e-8
    return len(x),largest

MAPS = ['keep','flip','follow','invert']
PROPOSALS = ['pair','open','blind','bit','limited','static_pair']
METHODS = PROPOSALS + ['anchor0','gate_direct','gate_anchor0','mixed_direct','mixed_anchor0'] + prev.METHODS
COMPARE = ['ignore','direct','guard_dp','anchor','profile','peak','local','root_anchor',
           'dp32','dp28','gate','mixed','blind','limited','static_pair']


def equal(x, y):
    np.testing.assert_allclose(x, y, atol=1e-11, rtol=1e-12)


def reimplement(d, fitted, old):
    x, eligible, mixed, b, anchor = prev.rebuild(d)
    two = d['mask'].ravel() == 3
    permitted = two & mixed
    def score(tag):
        z = x if tag=='full' else x[:, :19]
        m = fitted[tag]
        f = (z-m['mean'])/m['scale']
        u,v = [2*prev.head(f,m[k])-1 for k in ('fixed','follow')]
        return u,v
    u,v = score('full')
    a,h = score('static')
    means = np.column_stack([u,v,a,h])
    gap = float(np.max(np.abs(d['moments'].reshape(-1,4)-means)))
    assert gap < 1.e-11
    def fixed(t):
        return (t < 0).astype(int)
    def flex(t,r):
        return np.where(abs(t) >= .90*abs(r), fixed(t), 2+fixed(r))
    loose = flex(u,v)
    with_bit = 2+fixed(v)
    orient = (anchor[:,0] != b).astype(int)
    restrict = np.where(eligible & ((1-2*orient)*.9*v > u),2+orient,0)
    choices = np.column_stack([permitted*loose, two*loose, permitted*fixed(u), permitted*with_bit,
                               permitted*restrict, permitted*flex(a,h)])
    np.testing.assert_array_equal(d['choice'].reshape(-1,6), choices)
    gain = .5*permitted*np.maximum(.9*np.abs(v)-np.abs(u),0)
    equal(gain, d['gain'].ravel())
    # All B45.15d actions reconstructed from the prior coefficients.
    original = []
    for name in prev.FIT:
        fit = old['fits'][name]
        z = (prev.subset(name,x)-fit['mean'])/fit['scale']
        original.append(eligible & (prev.head(z,fit['correct'])>.5))
    original.extend([eligible,eligible & mixed])
    np.testing.assert_array_equal(d['accept'].reshape(-1,5),np.column_stack(original))
    raw = d['potential'].reshape(-1,15,2)
    base = np.column_stack([b,b])
    def adopt(use, arm):
        return np.where(use[:, None], arm, base)
    direct = raw[:,prev.OLD.index('direct')]
    zero = np.column_stack([anchor[:,0],anchor[:,0]])
    # Build all outputs with explicit xor for each received bit.
    potential = []
    for code in choices.T:
        first = b ^ (code % 2)
        potential.append(np.column_stack([first,first^(code>=2)]))
    potential.append(zero)
    for use in (original[0],original[-1]):
        potential.extend([adopt(use, direct),adopt(use, zero)])
    potential.extend(adopt(use, anchor) for use in original)
    table = np.concatenate([np.stack(potential,axis=1),raw],axis=1)
    np.testing.assert_array_equal(table,d['table'].reshape(table.shape))
    assert np.isin(table, (0,1)).all()
    return gap


def paired(a, b, w, record):
    fix = [int(w[(a[:,i] & ~b[:,i])].sum()) for i in range(2)]
    harm = [int(w[(~a[:,i] & b[:,i])].sum()) for i in range(2)]
    assert fix == record['fix'] and harm == record['harm']
    assert 19*(fix[0]-harm[0])+fix[1]-harm[1] == record['units20']


def summary(blocks, record):
    e,w,which,gain = [np.concatenate([b[j] for b in blocks]) for j in range(4)]
    n = int(w.sum())
    assert record['mass']==n
    assert record['bit_mass']==w[which > 1].sum()
    assert record['maps']=={k:int(w[which==j].sum()) for j,k in enumerate(MAPS)}
    equal(record['predicted_gain'], np.sum(w*gain))
    def wrong(name):
        return e[:,METHODS.index(name)]
    paired(wrong('blind'),wrong('pair'),w,record['realized_gain'])
    for k in METHODS:
        a,b = [int(w[flag].sum()) for flag in wrong(k).T]
        r = record['methods'][k]
        assert (r['honest'],r['inverted'],r['units20'])==(a,b,19*a+b)
        equal([(a*(100-q)+b*q)/n for q in [0,1,5,10,25,50]], r['percent'])
    for k, arms in [('all',['ignore','direct','anchor0','anchor']),
                    ('mixed',['ignore','mixed_direct','mixed_anchor0','mixed']),
                    ('gate',['ignore','gate_direct','gate_anchor0','gate'])]:
        row = record['factors'][k]
        refs = dict(zip(['D0','D1','A0','A1'],arms))
        assert set(row['edges'])=={'D0_D1','D0_A0','A0_A1','D1_A1','D0_A1'}
        for key, edge in row['edges'].items():
            a,b = key.split('_')
            paired(wrong(refs[a]),wrong(refs[b]),w,edge)
        z = [record['methods'][name] for name in arms]
        d0,d1,a0,a1 = [r['units20'] for r in z]
        assert (a0-a1)-(d0-d1)==row['interaction20']
        assert row['honest']==[r['honest'] for r in z]
        for name in ('D1','A1'):
            o = record['methods'][refs[name]]
            assert 10*(o['honest']+o['inverted'])-o['units20']==row['sham_minus_real20'][name]


def group_test(by_law, name, index, table):
    boot = np.zeros(20000, dtype=np.int64)
    r = np.random.default_rng([451554, index])
    delta = []
    fixed = harmed = 0
    for key in 'QL':
        e,w,_,_ = by_law[key]
        change = e[:, METHODS.index(name)].astype(int)-e[:, 0].astype(int)
        fixed += int(np.sum(w*(19*(change[:,0]>0)+(change[:,1]>0))))
        harmed += int(np.sum(w*(19*(change[:,0]<0)+(change[:,1]<0))))
        groups = (w*(19*change[:,0]+change[:,1])).reshape(576,-1).sum(1)
        counts = np.unique(groups,return_counts=True)
        bootstrap = r.multinomial(576, counts[1]/576, len(boot))
        boot += (bootstrap*counts[0]).sum(1)
        delta.extend(groups.tolist())
    assert (fixed, harmed) == (table['corrected20'],table['added20'])
    wins, losses = sum(a>0 for a in delta), sum(a<0 for a in delta)
    n = wins+losses
    assert (wins,losses,1152-n)==(table['wins'],table['losses'],table['ties'])
    numerator = sum(comb(n,k) for k in range(n+1) if abs(n-2*k)>=abs(wins-losses))
    with localcontext() as context:
        context.prec = 18
        assert table['p']==str(Decimal(numerator)/Decimal(2**n))
    assert str(numerator)==table['tail']
    ci = np.percentile(5*boot/(1152*72), [2.5,97.5])
    equal(ci, table['ci_points'])
    equal(5*sum(delta)/(1152*72),table['gain_points'])
    assert table['passed']==bool(sum(delta)>0 and wins>losses and 300*numerator<2**n and ci[0]>0)


def one_law(law, grid, fitted, old, source):
    with np.load(ROOT/f'{law}_potential.npz') as f, np.load(ROOT/f'{law}_labels.npz') as y:
        d = {**dict(f), **dict(y)}
    gap = reimplement(d, fitted, old)
    for k in ('seed','keep'):
        np.testing.assert_array_equal(grid[law+'_'+k],d[k])
    keep=d['keep']
    assert (keep.reshape(32,20).sum(1)==18).all()
    codes=grid[law+'_patterns']
    bits=np.array([[(int(v)>>j)&1 for j in range(4)] for v in codes])
    pos=np.argmax(abs(d['reading'][...,5:,8]),axis=3)
    np.testing.assert_array_equal(pos,d['address'])
    bit=bits[np.arange(len(codes))[None,:,None],pos]
    np.testing.assert_array_equal(bit,d['reply'])
    ordered=np.take_along_axis(d['table'],bit[...,None,None]^np.arange(2),-1)
    np.testing.assert_array_equal(ordered,d['decisions'])
    assert np.isin(d['truth'],[0,1]).all()
    if law in 'TQ':
        for k in ['table','accept','moments','choice','gain','address','reading','center']:
            np.testing.assert_array_equal(d[k],d[k][:,::-1,::-1])
        for k in ['truth','reply']:
            assert (d[k]!=d[k][:,::-1,::-1]).all()
    allowed=d['cuts']%4==0
    exits=allowed[...,::2].any(-1).astype(int)+2*allowed[...,1::2].any(-1)
    np.testing.assert_array_equal(exits,d['mask'])
    assert ((exits & (1<<d['truth']))!=0).all()
    assert (exits[...,None,None] & (1<<ordered)).all()
    assert d['true_paths'].any(-1).all() and not (d['true_paths'] & ~allowed).any()
    assert not d['bad_input'].any() and d['available'].all()
    e=ordered!=d['truth'][...,None,None]
    k=bits.sum(-1)
    world=e.shape[2]
    bins=np.bincount(k)
    strata=3 if world==2 else 2
    mass=np.array([72//(strata*bins[v]*world) if v<strata else 0 for v in k])
    assert mass.sum()*world==72
    def extract(take, selected):
        return (e[take].reshape(-1,len(METHODS),2),
                np.broadcast_to(selected[None,:,None],exits[take].shape).flatten(),
                d['choice'][...,0][take].ravel(),d['gain'][take].ravel())
    saved={}
    for key, take in [('all',np.ones(640,bool)), ('release',keep)]:
        block=source[key]
        s=block['safety']
        m=exits[take]
        assert len(m)==s['groups']==block['groups']
        assert [m.size,int((m<3).sum()),int((m==3).sum()),int(d['true_paths'][take].sum())] == [
            s[v] for v in ('n','correct','ambiguous','references')]
        assert all(s[v]==0 for v in ('wrong','empty','invalid','missing','excluded','lost_groups','removed','outside'))
        equal((1-s['upper'])**len(m),.01)
        assert s['passed'] and s['upper']<.01
        equal(d['max_error'][take].max(),s['max_error'])
        for j in np.unique(k):
            summary([extract(take,(k==j).astype(int))],block['flips'][str(j)])
            if j==2:
                assert (e[take][:,k==2].sum((1,2,4))==12).all()
        saved[key]=extract(take,mass)
    return saved,gap


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    prev.check(ROOT/'results.json',BOUND_SCORE)
    r=json.loads((ROOT/'results.json').read_bytes())
    prev.check(ROOT/'bound.json',r['bound'])
    assert r['bound']=='4ceae0a78bf55e039bdb5e8f9bffd4ca2bf1f249168fecf78eccf76d21f06673'
    lock=json.loads((ROOT/'bound.json').read_bytes())
    assert len(lock['sha256'])==47 and len(r['labels'])==5
    for k, h in {**lock['sha256'], **r['labels']}.items():
        prev.check(ROOT/k,h)
    assert lock['methods']==r['methods']==METHODS and r['q_percent']==[0,1,5,10,25,50]
    prev.check(ROOT/'model.json',FIT_DIGEST)
    model=json.loads((ROOT/'model.json').read_bytes())
    old=json.loads((prev.ROOT/'model.json').read_bytes())
    n,grad=audit_fit(model)
    with np.load(ROOT/'design.npz') as f:
        grid=dict(f)
    ids=np.concatenate([grid[k+'_seed'] for k in 'TQRJL'])
    assert len(np.unique(ids))==len(ids)==3200
    with np.load(prev.ROOT/'design.npz') as f:
        for k in f:
            if k.endswith('seed'):
                assert not np.intersect1d(ids,f[k]).size
    groups={'all':{},'release':{}}
    worst=0.
    total=np.zeros(4,dtype=int)
    for law in 'TQRJL':
        cases,gap=one_law(law,grid,model,old,r['scores'][law])
        worst=max(worst,gap)
        for key in groups:
            groups[key][law]=cases[key]
        stats=r['scores'][law]['release']['safety']
        total+=[stats[k] for k in ['n','correct','ambiguous','references']]
    for key, names, cohort in [('primary','QL','release'),('secondary','TRJ','release'),
                                ('unfiltered','QL','all'),('secondary_unfiltered','TRJ','all')]:
        assert r[key]['groups']==len(names)*(576 if cohort=='release' else 640)
        summary([groups[cohort][k] for k in names],r[key])
    assert len(r['contrasts'])==15 and len(r['checks'])==7
    for j,name in enumerate(COMPARE):
        group_test(groups['release'], name, j, r['contrasts'][name])
    def layer(law,k):
        return r['scores'][law]['release']['flips'][str(k)]
    for law,k in [(l,0) for l in 'TQRJL']+[('T',2),('Q',2)]:
        ref = 'ignore' if k==0 else 'anchor'
        check=r['checks'][f'{law}_{k}/{ref}']
        errors=layer(law,k)['methods']
        gap=errors['pair']['percent'][2]-errors[ref]['percent'][2]
        equal(gap,check['extra_points'])
        assert (gap<=.10000000001)==check['passed']
    l=layer('L',0)['methods']
    q=layer('Q',2)['methods']
    extra=l['gate']['honest']-l['gate_direct']['honest']
    bit=q['gate_anchor0']['units20']-q['gate']['units20']
    assert l['ignore']['honest']==l['gate_direct']['honest']
    assert r['mechanism']==dict(L0_direct_unchanged=True,L0_accurate_anchor_added=extra,Q2_bit_gain20=bit,
                                replicated=extra>0 and bit>0)
    flags=dict(comparisons=all(v['passed'] for v in r['contrasts'].values()),
               safeguards=all(v['passed'] for v in r['checks'].values()),retention=True)
    assert r['flags']==flags and r['replace']==all(flags.values())
    print('Development rows, maximum fit gradient, moment difference', n,grad,worst)
    print('Released, unique, ambiguous, true paths', *total)
    print('Primary errors in percent')
    for k, v in r['primary']['methods'].items():
        print(k,round(v['percent'][2],6))
    print('Mechanism',r['mechanism'])
    print('Checks',flags,'Replace',r['replace'])


if __name__=='__main__':
    main()
