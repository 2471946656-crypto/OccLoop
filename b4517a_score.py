"""B45.17a. Score the committed camera bank in a separate process.

The camera generator and its decoders are never imported. Require the exact
published prediction manifest. No scoring takes place in the unsealed phase.
"""
import argparse
import csv
from decimal import Decimal,localcontext
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
import math
import numpy as np
from b4514_packets import references
from b4517a_core import (ROOT,CODES,COMPARE,LAWS,PAIRS,RIGS,MODES,AXIS,ORDER,SIZE,BLOCKS,
                         bound,digest,save,load,path,dump,same)

ALPHA=0.05/40
KEYS=('G','G0','P','P0','L','L0','B')
PREFIX=('address','policies','mask','cuts','available','center')


def stable(values):
    return sha256(np.ascontiguousarray(values,dtype='<i4').tobytes()).hexdigest()


def pct(num,den):
    return float(Fraction(int(num)*100,int(den)))


def upper(k,n):
    if not k:
        return -math.expm1(math.log(ALPHA)/n)
    if k>=n:
        return 1.
    low,high=0.,1.
    for _ in range(65):
        p=(low+high)/2
        if sum(math.comb(n,a)*p**a*(1-p)**(n-a) for a in range(k+1))>ALPHA:
            low=p
        else:
            high=p
    return high


def bootstrap(delta,index):
    """Sorted integer totals. Coincident outcomes never become independent groups."""
    n=len(delta)
    assert n==720 and delta.dtype.kind=='i'
    rng=np.random.PCG64([451722,index])
    low=(1<<64)%n
    scores=[]
    for _ in range(40):
        required=n*500
        parts=[]
        while required:
            v=rng.random_raw(required)
            v=v[v>=low]
            parts.append(v%n)
            required-=len(v)
        slots=np.concatenate(parts).reshape(500,n)
        scores.append(delta[slots].sum(1,dtype=np.int64))
    z=np.sort(np.concatenate(scores))
    assert len(z)==20000
    return int(z[499]),int(z[19499]),stable(z)


def contrast(a,b,index,units):
    diff=b.astype(np.int64)-a
    assert diff.shape==(720,) and units in (8,32)
    win=int((diff>0).sum())
    lose=int((diff<0).sum())
    m=win+lose
    tail=min(2**m,2*sum(math.comb(m,i) for i in range(min(win,lose)+1)))
    with localcontext() as ctx:
        ctx.prec=18
        p=str(Decimal(tail)/(2**m))
    lo,hi,h=bootstrap(diff,index)
    net=int(diff.sum())
    n=len(diff)*units
    outcome='unresolved'
    if tail*480<2**m:
        if win>lose and lo>0 and net>0:
            outcome='better'
        if win<lose and hi<0 and net<0:
            outcome='worse'
    return dict(n=n,net20=net,net=net/20,gain_pp=pct(net,20*n),
                wins=win,losses=lose,ties=len(diff)-m,p=p,lo20=lo,hi20=hi,
                lo_pp=pct(lo,20*n),hi_pp=pct(hi,20*n),verdict=outcome,
                difference_sha256=stable(diff),bootstrap_sha256=h),diff


def images(raw):
    n=raw['counts']
    buf=np.zeros((n.size,19200),'u1')
    row=np.repeat(np.arange(n.size),n.ravel())
    idx=raw['index']
    assert len(row)==len(idx)==len(raw['pixels']) and (raw['pixels']>0).all()
    assert ((np.diff(row)>0)|(np.diff(idx.astype(int))>0)).all()
    buf[row,idx]=raw['pixels']
    return buf.reshape(*n.shape,19200)


def label_block(raw,d):
    """Every counterfactual has its own measured ordering of the exit centers."""
    sh=(SIZE,2,5,2)
    assert d['address'].shape==sh and d['center'].shape==(*sh,9,2,2)
    i,rig,f,w=np.indices(sh).reshape(4,-1)
    j=ORDER[d['clock'][i,rig]]
    def branch(k):
        return raw[k][i[:,None],w[:,None],j]
    y=references(dict(actual=branch('actual'),rotation=branch('rotation'),
                      envelope=raw['envelope'][i],center=d['center'].reshape(-1,9,2,2)))
    labels={k:v.reshape(*sh,*v.shape[1:]) for k,v in y.items()}
    a=d['address'].ravel()
    assert np.isin(a,range(4)).all()
    labels['status']=(f==a+1).reshape(sh)
    # Only one tail exposure can differ relative to normal. Count changed pixels
    # at the same time and between worlds, without reading any unselected window.
    body=images(raw)
    delta=np.zeros(len(i),np.int32)
    twin=np.zeros(len(i),np.int32)
    for slot in range(4):
        t=j[:,slot+5]-5
        flag=(f==slot+1).astype(int)
        shot=body[i,rig,flag,w,t]
        delta+=(shot!=body[i,rig,0,w,t]).sum((1,2)).astype(np.int32)
        twin+=(shot!=body[i,rig,flag,1-w,t]).sum((1,2)).astype(np.int32)
    labels['changed_pixels']=delta.reshape(sh)
    labels['different_pixels']=twin.reshape(sh)
    same(labels['different_pixels'][...,0],labels['different_pixels'][...,1])
    assert not labels['changed_pixels'][:,:,0].any()
    return labels


def safety(law,rig,f,d,y):
    ix=np.s_[:,rig,f]
    m=d['mask'][ix]
    t=y['truth'][ix]
    valid=(d['cuts'][ix]&3)==0
    same(m,valid[...,::2].any(-1).astype(int)+2*valid[...,1::2].any(-1))
    options=d['policies'][ix]
    missing=(t<0)|~np.isin(m,[1,2,3])|~np.isin(options,[0,1]).all((-2,-1))
    invalid=y['bad_input'][ix]|~d['available'][ix]
    erased=y['true_paths'][ix]&~valid
    outside=((m[...,None,None]&(1<<options.clip(0,1)))==0)|~np.isin(options,[0,1])
    loss=(t<0)|((m&(1<<t.clip(0,1)))==0)
    groups=int(loss.any(-1).sum())
    limit=upper(groups,len(m))
    ok=not(groups or invalid.any() or missing.any() or erased.any() or outside.any() or limit>=.01)
    return dict(law=law,rig=RIGS[rig],execution=f,n=m.size,groups=len(m),
                singleton=int(((m==1)|(m==2)).sum()),ambiguous=int((m==3).sum()),
                empty=int((m==0).sum()),missing=int(missing.sum()),invalid=int(invalid.sum()),
                excluded=int(loss.sum()),lost_groups=groups,upper=limit,
                true_paths=int(y['true_paths'][ix].sum()),removed=int(erased.sum()),
                outside=int(outside.sum()),max_error=float(y['max_error'][ix].max()),passed=ok)


def exposure(law,rig,f,d,y):
    ix=np.s_[:,rig,f]
    a=d['address'][ix]
    r=y['status'][ix]
    delta=y['changed_pixels'][ix]
    same(r,(f==1+a))
    target=1 if law[0]=='F' else 2
    missed=d['clock'][:,rig]!=target
    equal=y['different_pixels'][ix][:,0]==0
    answers=d['policies'][ix]
    y0=y['truth'][ix]
    opposite=y0.sum(1)==1
    agree=(a[:,0]==a[:,1])&(answers[:,0]==answers[:,1]).all((1,2))&(r[:,0]==r[:,1])
    bad=missed&~(equal&opposite&agree)
    return dict(law=law,rig=RIGS[rig],execution=f,n=a.size,missed_pairs=int(missed.sum()),
                equal_pairs=int(equal.sum()),wrong_clock_violations=int(bad.sum()),
                equal_on_effective=int((~missed&equal).sum()),
                changed=int((delta>0).sum()),changed_pixels=int(delta.sum()),
                moved_address=int((a!=d['address'][:,rig,0]).sum()),
                query_on_reversal=int(r.sum()),query_on_invisible_reversal=int((r&(delta==0)).sum()),
                identity_order_changed=int((y0!=y['truth'][:,rig,0]).sum()))


def risk(errors,true):
    """Return expected 1/20-unit losses, holding the observed frames and address fixed."""
    e0,e1=errors[...,0],errors[...,1]
    accurate=np.where(true,e1,e0)
    noisy=np.where(true,e0,e1)
    actual=19*accurate+noisy
    return e0,accurate,noisy,actual


def group_values(pred,y,names):
    t=y['truth']
    state=y['status']
    d={}
    for tag,name in CODES.items():
        bits=pred['policies'][...,names.index(name),:]
        if tag=='B':
            same(bits[...,0],bits[...,1])
        d[tag]=(bits!=t[...,None]).astype(np.int16)
    return d,state


def aggregate(err,state):
    base,right,noise,total=risk(err,state)
    true_gain=int((base-right).sum())
    false_change=int((base-noise).sum())
    ok_hits=int((state&(base>right)).sum())
    bad_hits=int((state&(base<right)).sum())
    recovered=int(((~state)&(base>noise)).sum())
    damaged=int(((~state)&(base<noise)).sum())
    assert ok_hits-bad_hits==true_gain and recovered-damaged==false_change
    assert 19*true_gain+false_change==int((20*base-total).sum())
    summary=dict(n=base.size,query_on_reversal=int(state.sum()),constant0=int(base.sum()),
                 accurate=int(right.sum()),inaccurate=int(noise.sum()),
                 corrected_on_true1=ok_hits,damaged_on_true1=bad_hits,
                 corrected_on_false1=recovered,damaged_on_false1=damaged,
                 expected20=int(total.sum()),expected=int(total.sum())/20,
                 expected_percent=pct(total.sum(),20*base.size),
                 net_vs_fixed20=19*true_gain+false_change,
                 net_vs_fixed=(19*true_gain+false_change)/20)
    return summary,total.sum(1,dtype=np.int32),20*base.sum(1,dtype=np.int32)


def score_law(law,names,grid,write):
    pieces,labels=[],[]
    for k in range(BLOCKS):
        raw=load(path(law,k))
        with np.load(path(law,k,True)) as f:
            d={key:f[key] for key in (*PREFIX,'clock')}
        sl=slice(k*SIZE,(k+1)*SIZE)
        for name in ('seed','keep','beta'):
            same(raw[name],grid[name][sl])
        labels.append(label_block(raw,d))
        pieces.append(d)
    def join(xs):
        return {name:np.concatenate([v[name] for v in xs]) for name in xs[0]}
    full=join(labels)
    d=join(pieces)
    file=ROOT/(law+'_labels.npz')
    if write and not file.exists():
        save(file,**full)
    with np.load(file,allow_pickle=False) as f:
        assert set(f)==set(full)
        for k,v in full.items():
            same(v,f[k])
    def rows(x):
        return {k:v[grid['keep']] for k,v in x.items()}
    d,y=rows(d),rows(full)
    safe,physical=[],[]
    for rig in (0,1):
        for f in range(5):
            safe.append(safety(law,rig,f,d,y))
            physical.append(exposure(law,rig,f,d,y))
    print('B4517A_LABELS',law,digest(file),flush=True)
    return group_values(d,y,names),safe,physical


def emit(name,rows,write):
    stream=StringIO()
    writer=csv.DictWriter(stream,list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    b=stream.getvalue().encode()
    target=ROOT/(name+'.csv')
    if write and not target.exists():
        with target.open('xb') as f:
            f.write(b)
    assert target.read_bytes().replace(b'\r\n',b'\n')==b
    return sha256(b).hexdigest()


def assemble(all_laws):
    tests,policies,net,mixtures,per_group=[],[],[],[],[]
    for population,laws in PAIRS.items():
        totals={}
        for mode in MODES:
            use=slice(0,1) if mode=='normal' else slice(1,5)
            units=8 if mode=='normal' else 32
            def merge(xs):
                return np.stack([x[:,:,use] for x in xs],1)
            state=merge([all_laws[k][1] for k in laws]).reshape(720,units)
            values={}
            for code in CODES:
                e=merge([all_laws[k][0][code] for k in laws]).reshape(720,units,2)
                block,v,base=aggregate(e,state)
                policies.append(dict(population=population,mode=mode,method=code,**block))
                values[code],values[code+'0']=v,base
                if code=='B':
                    same(v,base)
            per_group.append(np.stack([values[k] for k in KEYS]))
            for left,right in COMPARE:
                info,diff=contrast(values[left],values[right],len(tests),units)
                totals[mode,left,right]=int(diff.sum())
                tests.append(dict(test=len(tests)+1,population=population,mode=mode,
                                  candidate=left,reference=right,**info))
                net.append(diff)
        for left,right in COMPARE:
            a=4*totals['normal',left,right]
            b=totals['single',left,right]
            p=Fraction(a,a-b) if a!=b else None
            cross=(p is not None and 0<=p<=1)
            mixtures.append(dict(population=population,candidate=left,reference=right,
                denominator=720*32*20,normal_num=a,single_num=b,
                crossing=str(p) if cross else '',cross_percent=float(100*p) if cross else ''))
    assert len(tests)==24 and len(policies)==16
    return tests,policies,mixtures,np.stack(net),np.stack(per_group)


def main(lock,write):
    assert len(lock)==64 and digest(ROOT/'bound.json')==lock
    expected,cfg,grid=bound()
    assert expected==lock
    groups,checks,physical={},[],[]
    for law in LAWS:
        groups[law],keep,camera=score_law(law,cfg['policies'],grid,write)
        checks.extend(keep)
        physical.extend(camera)
    tests,policies,mix,delta,risk20=assemble(groups)
    tables=dict(contrasts=tests,errors=policies,mixture=mix,retention=checks,execution=physical)
    files={k:emit(k,v,write) for k,v in tables.items()}
    data=dict(seed=grid['seed'][grid['keep']],gain20=delta,risk20=risk20)
    path=ROOT/'groups.npz'
    if write and not path.exists():
        save(path,**data)
    stored=load(path)
    assert set(data)==set(stored) and risk20.shape==(4,7,720) and delta.shape==(24,720)
    for k,v in data.items():
        same(stored[k],v)
    ok=all(s['passed'] for s in checks)
    twins=not any(t['wrong_clock_violations'] for t in physical)
    def passes(rows):
        return bool(rows) and all(t['verdict']=='better' for t in rows)
    passes_single={tag:passes([t for t in tests if t['candidate']==tag and t['reference']==tag+'0'
                               and t['mode']=='single']) for tag in 'GPL'}
    superior=passes([t for t in tests if t['candidate']=='P' and t['reference'] in 'GBL'])
    report=dict(bound=lock,methods=KEYS,law_order=LAWS,modes=MODES,comparisons=COMPARE,
                tables=files,gain20=stable(delta),risk20=stable(risk20),
                both_images_single_reversal={k:v and ok and twins for k,v in passes_single.items()},
                learned_dominance=ok and twins and superior,safety=ok,wrong_clock_indistinguishable=twins)
    if write:
        dump(ROOT/'results.json',report)
    assert json.loads((ROOT/'results.json').read_bytes())==json.loads(json.dumps(report))
    print('B4517A_SCORE',json.dumps(report,sort_keys=True),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--lock',required=True)
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    main(args.lock,args.write)
