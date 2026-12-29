"""One named evaluation of the signed B45.16 observation packets."""
import json,math
import numpy as np
from b4513_grid import npz
from b4516_spec import (DATA,GRID,IDS,PLANS,N,STEP,STUDY,LAWS,TIME,D,OMEGA,ALPHA,PHYSICAL,OPTICS,
                        SENSORS,COST,REFERENCE,GUARD,TESTS,RESULTS,shard,frozen,labels,digest)
from b4516_camera import trajectory
from b4516_bank import checked,verify
from b4516_dp import certificate


def gap(images):
    # count all different pixels, in the actual arm rather than the stored byte difference
    y=images.copy()
    y[:,:,:,1]+=y[:,:,:,0]
    result=(y[:,0]!=y[:,1]).sum((-1,-2,-3))
    return result


def targets(law,g,p):
    theta=[]
    bad=[]
    counts=[]
    for j in range(N//STEP):
        with np.load(shard(law,j)) as f:
            raw=dict(f)
        sl=slice(j*STEP,j*STEP+STEP)
        for k in ['seed','keep']:
            np.testing.assert_array_equal(g[k][sl],raw[k])
        counts.append(gap(raw.pop('values')))
        for i in range(STEP):
            z=trajectory(law,{k:x[i] for k,x in raw.items()})
            theta.append(z['angle'][...,4])
            bad.append(z['fault'])
    # [group, plan, world, frame]
    source=np.stack(theta)[:,:,IDS].swapaxes(1,2)
    fault=np.stack(bad)[:,:,IDS].swapaxes(1,2)
    actual=source[:,None,None]
    err=p['axis']-actual
    nearest=np.rint(err/np.pi).astype(int)
    residual=np.abs(err-np.pi*nearest)
    bound=np.where(fault[:,None,None],0,residual).max(-1)
    first=np.array([row.index(0) for row in PLANS.values()])
    at_entry=np.take_along_axis(nearest,first[None,None,None,:,None,None],axis=-1)[...,0]
    answer=((nearest[...,8]-at_entry)%2).astype('i1')
    assert np.min(abs(np.cos(err[...,8])))>.8
    ticks=GRID[IDS][None,:,None,:]
    span=np.where(fault,ticks,-1000).max(-1)-np.where(fault,ticks,1000).min(-1)
    span=span.clip(min=0)
    delta=np.concatenate(counts)[...,IDS].sum(-1)
    # The explicit extended window check is only diagnostic for the declared long fault.
    y=dict(theta=source,fault=fault,window_span=span,max_angle_error=bound,truth=answer,
           different_pixels=delta)
    if law=='L':
        x=p['axis'][:,:,:,3,:,1:]
        wide=certificate(x.reshape(-1,8),PLANS['spread6'][1:],d=65)[0]
        y['extended']=wide.reshape(x.shape[:-1])
    return y


def upper(k,n):
    tail=.05/PHYSICAL
    if k==0:
        return -math.expm1(math.log(tail)/n)
    if k==n:
        return 1.
    lo,hi=0.,1.
    for _ in range(60):
        p=(lo+hi)/2
        s=math.fsum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k+1))
        if s>tail:
            lo=p
        else:
            hi=p
    return hi


def counts(law,p,y,take,j,k,v):
    tag=list(PLANS)[v]
    idx=(take,j,k,v)
    a=p['answer'][idx]
    truth=y['truth'][idx]
    masks=p['feasible'][idx]
    loose=p['pairwise'][idx]
    one=p['one'][idx]
    singleton=np.isin(masks,[1,2])
    lost=(masks&(1<<truth))==0
    correct=singleton&~lost
    peers=singleton&lost
    outside=(masks[...,None,None]&(1<<a))==0
    err=a!=truth[...,None,None]
    n=len(truth)
    miss=int(lost.any(1).sum())
    violated=(y['max_angle_error'][idx]>ALPHA+1.e-10)|(y['window_span'][take,v]>=D)
    assert not (lost&~violated).any()
    assert not (masks&~loose).any() and not (one&~masks).any()
    assert not (outside[:,:,COST.index(GUARD)]&(masks[...,None]!=0)).any()
    limit=upper(miss,n)
    records={}
    for i,name in enumerate(COST):
        parent=err[:,:,COST.index(REFERENCE),0]
        z=err[:,:,i,0]
        records[name]=dict(wrong=int(z.sum()),wrong_report=int(err[:,:,i,1].sum()),
                           rescued=int((parent&~z).sum()),damaged=int((~parent&z).sum()),
                           outside=int(outside[:,:,i,0].sum()),groups=int(z.any(1).sum()))
    equals=y['different_pixels'][idx]==0
    twin=(truth[:,0]!=truth[:,1])&equals
    same_prediction=np.all(a[:,0]==a[:,1],axis=(1,2))
    assert (same_prediction|~equals).all()
    assert (err[twin,0]!=err[twin,1]).all()
    expected=(law,tag) in [('K','tight6'),('E','even6'),('L','tight6'),('L','spread6')]
    changed=p['answer'][idx][:,:,COST.index(GUARD),0]!=a[:,:,COST.index(REFERENCE),0]
    assert not (changed&~singleton).any()
    ok=not (lost.any() or violated.any()) and limit<.01
    item=dict(groups=n,packets=n*2,fault_frames=int(y['fault'][take,v].sum()),
              several_frames=int((y['fault'][take,v].sum(2)>1).sum()),
              violated=int(violated.sum()),peak_angle=float(y['max_angle_error'][idx].max()),
              same=int(equals.sum()),twins=int(twin.sum()),witness=expected,
              distinct_min=int(y['different_pixels'][idx].min()),
              pair_single=int(np.isin(loose,[1,2]).sum()),new_single=int(((loose==3)&singleton).sum()),
              correct=int(correct.sum()),empty=int((masks==0).sum()),both=int((masks==3).sum()),
              false_single=int(peers.sum()),excluded=int(lost.sum()),affected=miss,upper=limit,
              changed_by_guard=int(changed.sum()),ok=bool(ok),policies=records)
    if law=='L' and tag=='spread6':
        z=y['extended'][take,j,k]
        item['wider']=dict(both=int((z==3).sum()),excluded=int(((z&(1<<truth))==0).sum()))
    return item


def exact_test(delta,j):
    win=int((delta>0).sum())
    lose=int((delta<0).sum())
    n=win+lose
    num=min(2**n,2*sum(math.comb(n,i) for i in range(min(win,lose)+1)))
    small=(num*20*len(TESTS))<(1<<n)
    values,freq=np.unique(delta,return_counts=True)
    rng=np.random.default_rng([4516114,j])
    effect=rng.multinomial(len(delta),freq/len(delta),size=20000)@values
    low,high=np.percentile(50*effect/len(delta),[2.5,97.5])
    result='unresolved'
    if win>lose and small and low>0 and delta.sum()>0:
        result='fewer'
    if win<lose and small and high<0 and delta.sum()<0:
        result='more'
    return dict(gain_pp=float(50*delta.mean()),lo=float(low),hi=float(high),wins=win,losses=lose,
                ties=len(delta)-n,p=num/(1<<n),p_num=str(num),p_exp=n,decision=result)


def compare(loss,g):
    tests=[]
    for j,spec in enumerate(TESTS):
        family,law,optic,*pair=spec
        def value(plan,sensor,method):
            p=list(PLANS).index(plan)
            index=0 if method=='set' else COST.index(method)+1
            return loss[law][g['keep'],OPTICS.index(optic),SENSORS.index(sensor),p,index]
        left,right=value(*pair[:3]),value(*pair[3:])
        tests.append(dict(family=family,law=law,optic=optic,first=pair[:3],second=pair[3:],
                          n=2*len(left),errors=[int(left.sum()),int(right.sum())],
                          **exact_test(right-left,j)))
    return tests


def main():
    if not __debug__ or RESULTS.exists():
        raise ValueError('Use assertions and preserve the first score')
    g=checked()
    signature=verify()
    hashes,checks,loss={},{},{}
    for law in LAWS:
        with np.load(frozen(law)) as f:
            p=dict(f)
        y=targets(law,g,p)
        path=labels(law)
        if path.exists():
            with np.load(path) as f:
                assert set(y)==set(f)
                for k in y:
                    np.testing.assert_array_equal(y[k],f[k])
        else:
            npz(path,**y)
        hashes[path.name]=digest(path)
        loss[law]=np.concatenate([((1<<y['truth'])!=p['feasible'])[...,None],
                                 p['answer'][...,0]!=y['truth'][...,None]],axis=-1).sum(-2).astype('i2')
        for j,optic in enumerate(OPTICS):
            for k,sensor in enumerate(SENSORS):
                for v,plan in enumerate(PLANS):
                    name='_'.join([law,optic,sensor,plan])
                    checks[name]={split:counts(law,p,y,mask,j,k,v)
                                  for split,mask in [('all',np.ones(N,bool)),('release',g['keep'])]}
        print(law,'scored',flush=True)
    results=compare(loss,g)
    eligible=[a['release'] for key,a in checks.items() if key.split('_')[0] in STUDY]
    assert len(eligible)==PHYSICAL
    flags=dict(risk=all(z['ok'] for z in eligible),
               indistinguishable=all(a['all']['twins']==N for a in checks.values() if a['all']['witness']),
               regime=all(a['release']['correct']==2*int(g['keep'].sum())
                          for key,a in checks.items() if key.startswith(('K_','E_','S_','R_'))
                          and key.endswith(('_spread6','_spread7'))))
    for family in ['coverage','total','same_dp','decoder','light','rate']:
        rows=[x for x in results if x['family']==family]
        assert rows
        flags[family]=all(x['decision']=='fewer' for x in rows)
    stats=dict(lock=signature,hashes=hashes,flags=flags,arms=checks,tests=results)
    tmp=DATA/'results.part.json'
    tmp.write_bytes((json.dumps(stats,allow_nan=False,separators=(',',':'))+'\n').encode())
    tmp.replace(RESULTS)
    print(digest(RESULTS),flags)


if __name__=='__main__':
    main()
