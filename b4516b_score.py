"""Pre-specified first scoring of signed and symmetric dose, at nominal and shifted clocks."""
import math,json
import numpy as np
from b4513_grid import npz
from b4516_score import gap
from b4516b_spec import (STUDY,LAWS,N,STEP,TESTS,PHYSICAL,GRID,IDS,JITTER,ALPHA,BURST,WIDTH,
                         PLANS,COST,SENSORS,OPTICS,DATA,RESULTS,targets,shard,potential,label,digest)
from b4516b_visual import trajectory
from b4516b_bank import checked,verify

same=np.testing.assert_array_equal
RANK=COST.index('clock_dp')


def labels(law,g,p):
    theta=[]
    when=[]
    damaged=[]
    amounts=[]
    differences=[]
    for j in range(N//STEP):
        with np.load(shard(law,j)) as f:
            r=dict(f)
        s=slice(j*STEP,j*STEP+STEP)
        same(r['seed'],g['seed'][s])
        same(r['keep'],g['keep'][s])
        differences.append(gap(r.pop('values')))
        for i in range(STEP):
            m=trajectory(law,{k:v[i] for k,v in r.items()})
            theta.append(m['axis'])
            when.append(m['time'])
            damaged.append(m['affected'])
            amounts.append(m['fraction'].sum(-1))
    angle=np.stack(theta)[:,:,IDS].swapaxes(1,2)
    fault=np.stack(damaged)[:,:,IDS].swapaxes(1,2)
    dwell=np.stack(amounts)[:,:,IDS].swapaxes(1,2)
    actual=np.stack(when)[:,IDS]
    separation=np.diff(actual,axis=-1)
    assert (separation>=25000).all() and dwell.max()<=WIDTH
    slip=abs(actual-GRID[IDS]*5000).max(-1)
    delta=p['axis']-angle[:,None,None]
    residual=np.rint(delta/np.pi).astype('i4')
    truth=((residual[...,8]-residual[...,1])%2).astype('i1')
    # On invalid packets the set is uninformative and the forced choice is 0.
    # All examples remain in the denominator. No safety claim is then allowed.
    error=abs(delta-np.pi*residual)
    clean=np.where(fault[:,None,None],0,error).max(-1)
    changed=np.concatenate(differences)[...,IDS].sum(-1)
    return dict(theta=angle,fault=fault,dwell=dwell,actual=actual,offset=slip,
                different_pixels=changed,max_error=clean,truth=truth)


def binomial(k,n):
    if k==0:
        return -math.expm1(math.log(.05/PHYSICAL)/n)
    if k>=n:
        return 1.
    low,high=0.,1.
    for _ in range(64):
        q=(low+high)/2
        total=math.fsum(math.comb(n,i)*q**i*(1-q)**(n-i) for i in range(k+1))
        if total>.05/PHYSICAL:
            low=q
        else:
            high=q
    return high


def quality(candidates,true):
    lost=candidates&(1<<true)==0
    count=int(lost.any(1).sum())
    return dict(correct=int((candidates==1+true).sum()),empty=int((candidates==0).sum()),
                both=int((candidates==3).sum()),wrong_single=int((lost&(candidates!=0)).sum()),
                excluded=int(lost.sum()),groups=count,upper=binomial(count,len(lost)))


def item(law,p,y,s,i,j,k):
    idx=s,i,j,k
    key=list(PLANS)[k]
    mask=p['masks'][idx]
    valid=p['valid'][idx]
    truth=y['truth'][idx]
    out=p['answer'][idx]
    duration=p['durations2'][idx][:,:,1]
    other=np.take_along_axis(duration,(1-truth)[...,None].astype(int),axis=2)[...,0]
    same_picture=y['different_pixels'][idx]==0
    inverse=truth[:,0]!=truth[:,1]
    twin=same_picture&inverse
    for field in ('answer','masks','query','durations2','price'):
        x=p[field][idx]
        same(x[same_picture,0],x[same_picture,1])
    assert (out[twin,0]==out[twin,1]).all()
    assert np.isin(mask,[0,1,2,3]).all()
    wear=mask[:,:,1]
    outer=p['outer'][idx]
    lost=(wear&(1<<truth))==0
    bad=y['max_error'][idx]>ALPHA+1.e-10
    time=y['offset'][s,k]>JITTER
    assert not (lost&valid&~bad&~time[:,None]).any()
    inside=(wear[...,None]&(1<<out[:,:,RANK]))!=0
    assert not ((~inside)&(wear[...,None]!=0)).any()
    rates={}
    for q,tag in enumerate(COST):
        issue=out[:,:,q]!=truth[...,None]
        base=out[:,:,3,0]!=truth
        failed=issue[...,0]
        rates[tag]=dict(errors=int(failed.sum()),reverse=int(issue[:,:,1].sum()),
                        corrected=int((base&~failed).sum()),damaged=int((~base&failed).sum()),
                        outside_clock=int((wear&(1<<out[:,:,q,0])==0).sum()))
    fields={name:quality(mask[:,:,q],truth) for q,name in enumerate(['nominal','clock','wide'])}
    fields['outer']=quality(outer,truth)
    clean=fields['clock']
    good=not (clean['excluded'] or bad.any() or time.any() or not valid.all()) and clean['upper']<.01
    residual=y['dwell'][s,k]
    cuts=sorted(int(z) for z in other[valid])
    return dict(groups=len(truth),n=truth.size,invalid=int((~valid).sum()),angle_bad=int(bad.sum()),
                max_error=float(y['max_error'][idx].max()),beyond=int(time.sum()),risk=bool(good),
                same=int(same_picture.sum()),twins=int(twin.sum()),
                two_touches=int((y['fault'][s,k].sum(-1)>1).sum()),
                partial_touches=int(((residual>0)&(residual<WIDTH)).sum()),
                more_unique=int(((outer==3)&np.isin(wear,[1,2])).sum()),
                other2_min=min(cuts,default=None),other2_median=float(np.median(cuts)) if cuts else None,
                other2_le_100=sum(z<=200000 for z in cuts),other2_le_120=sum(z<=240000 for z in cuts),
                coverage=fields,rules=rates,
                witness=(law,key) in [('J','spread6'),('Y','reserve6')])


def exact_test(delta,j):
    win=int((delta>0).sum())
    lose=int((delta<0).sum())
    n=win+lose
    num=min(2**n,2*sum(math.comb(n,i) for i in range(min(win,lose)+1)))
    small=(num*20*len(TESTS))<(1<<n)
    values,freq=np.unique(delta,return_counts=True)
    rng=np.random.default_rng([4516214,j])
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
    answers=[]
    for j,spec in enumerate(TESTS):
        family,law,optic,*pair=spec
        def value(name,plan,sensor,method):
            return loss[name,method][g['keep'],OPTICS.index(optic),SENSORS.index(sensor),list(PLANS).index(plan)]
        a,b=targets(family,law)
        left,right=value(a,*pair[:3]),value(b,*pair[3:])
        answers.append(dict(family=family,laws=[a,b],optic=optic,first=pair[:3],second=pair[3:],
                            n=2*len(left),errors=[int(left.sum()),int(right.sum())],
                            **exact_test(right-left,j)))
    return answers


def main():
    if not __debug__ or RESULTS.exists():
        raise ValueError('Protected first score')
    g=checked()
    signed=verify()
    hashes,items,loss={},{},{}
    for law in LAWS:
        with np.load(potential(law)) as f:
            p=dict(f)
        path=label(law)
        y=labels(law,g,p)
        if path.exists():
            with np.load(path) as f:
                assert set(y)==set(f)
                for k,v in y.items():
                    same(v,f[k])
        else:
            npz(path,**y)
        hashes[path.name]=digest(path)
        truth=y['truth']
        for j,key in enumerate(COST):
            loss[law,key]=(p['answer'][...,j,0]!=truth).sum(-1).astype('i2')
        for j,prefix in enumerate(['naive_','']):
            mask=p['masks'][...,j]
            loss[law,prefix+'set']=(mask!=truth+1).sum(-1).astype('i2')
            loss[law,prefix+'missing']=((mask&(1<<truth))==0).sum(-1).astype('i2')
        for i,optic in enumerate(OPTICS):
            for j,sensor in enumerate(SENSORS):
                for k,plan in enumerate(PLANS):
                    key='_'.join([law,optic,sensor,plan])
                    items[key]={split:item(law,p,y,s,i,j,k)
                                for split,s in [('release',g['keep']),('all',np.ones(N,bool))]}
        print(law,'scored',flush=True)
    tests=compare(loss,g)
    study=[v['release'] for k,v in items.items() if k[0] in STUDY]
    assert len(study)==PHYSICAL
    flags=dict(risk=all(z['risk'] for z in study),
               witnesses=all(a['all']['twins']==N for a in items.values() if a['all']['witness']),
               unique=all(a['release']['coverage']['clock']['correct']==1728 for k,a in items.items()
                          if k[0] in STUDY and k.endswith('reserve6')),
               conservative=all(a['release']['coverage']['wide']['excluded']==0 for a in items.values()))
    for family in sorted(set(t['family'] for t in tests)):
        flags[family]=all(u['decision']=='fewer' for u in tests if u['family']==family)
    result=dict(lock=signed,hashes=hashes,flags=flags,arms=items,tests=tests)
    temp=DATA/'results.part.json'
    temp.write_bytes((json.dumps(result,allow_nan=False,separators=(',',':'))+'\n').encode())
    temp.replace(RESULTS)
    print(digest(RESULTS),flags)


if __name__=='__main__':
    main()
