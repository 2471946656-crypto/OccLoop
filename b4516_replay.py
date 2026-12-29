"""B45.16 second computation from poses, raw pixels, and independent path enumeration."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,sys
import numpy as np
import b4514_verify as prior
from b4516_reference import brute
from b4516_schedule import recover

ROOT=Path(__file__).resolve().parent/'b45'/'bursts'
DATA=ROOT/'trial'
BOUND='01221876fac4eaacf969add5c9f3892067c0b66fd76131e7c7aefc60910c8ebe'
SCORE='f843b4bb28bf428ef12dba2ed1f90796b648fe4287e6fddeec3f1ad7a3d86a4a'
PLANS={'center3':[-200,-150,-100,-50,0,175,200,225,400],
       'tight6':[-50,0,127,132,137,264,269,274,400],
       'even6':[-50,0,57,114,171,229,286,343,400],
       'spread6':[-50,0,100,125,150,250,275,300,400],
       'spread7':[0,92,117,142,234,259,284,375,400]}
TICKS=np.array(sorted(set(sum(PLANS.values(),[]))))
IDS=np.searchsorted(TICKS,np.array(list(PLANS.values())))
MAPS=['K','E','S','R','L']
same=np.testing.assert_array_equal


def locked(path,signature):
    b=path.read_bytes()
    if sha256(b).hexdigest()!=signature:
        raise ValueError('Wrong input '+path.name)
    return json.loads(b) if path.suffix=='.json' else None


def check():
    lock=locked(DATA/'bound.json',BOUND)
    result=locked(DATA/'results.json',SCORE)
    assert result['lock']==BOUND and lock['plans']==PLANS
    assert lock['laws']==MAPS
    assert len(lock['sha256'])==126 and len(result['hashes'])==5
    for name,h in {**lock['sha256'],**result['hashes']}.items():
        locked(DATA/name,h)
    with np.load(DATA/'design.npz') as f:
        g=dict(f)
    same(g['grid'],TICKS)
    same(g['ids'],IDS)
    same(g['limits'],[.005,1.7,.12,25.])
    for b in range(48):
        s=slice(20*b,20*b+20)
        a,v=(np.random.default_rng([4516100,q,b]).permutation(20) for q in (1,2))
        same(g['seed'][s],a+1467700000+100*b)
        same(g['keep'][s],v<18)
    return g,locked(ROOT.parent/'arrow'/'model.json',lock['meter']),result


def compare(x,y,stats,name):
    e=np.max(abs(x-y)/(1+abs(y)))
    assert np.isfinite(e) and e<1.e-7,(name,e)
    stats[name+'_max']=max(stats[name+'_max'],float(e))


def rig(seed,base,row):
    rng=np.random.default_rng(seed+1000000)
    rng.uniform(.039,.057)
    rng.random()
    rng.uniform(-np.pi,np.pi)
    for c,sign in enumerate((-1,1)):
        k=sign*rng.uniform(.12,.36)
        r=np.exp(1j*k)
        x,y=rng.uniform(-.04,.04,2)
        zoom=rng.uniform(.88,1.06)
        pose=base[c]@np.array([[r.real,-r.imag,x],[r.imag,r.real,y],[0,0,1]])
        pose[:2]=zoom*pose[:2]+np.outer([79.5,59.5],(1-zoom)*pose[2])
        np.testing.assert_allclose(row['hom'][c],pose,rtol=0,atol=1.e-10)
    rng=np.random.default_rng([4516111,seed])
    u=rng.uniform
    vals=[u(.09,.093),u(-np.pi,np.pi),*rng.choice([-1,1],2),*u(-.048,.048,2),
          *u(-np.pi,np.pi,2),u(1.65,2.3),u(1.48,1.68),u(.26,1.74),u(.22,1.78),rng.choice([-1,1])*u(.6,1.4)]
    same(row['params'],vals)
    rng=np.random.default_rng([4516112,seed])
    same(row['width'],rng.uniform(.020,.022,len(TICKS)))
    same(row['polarity'],rng.choice([-1,1],len(TICKS)))
    same(row['shift'],rng.uniform(-1.,1.,(len(TICKS),2))*.004)


def poses(law,row,stats):
    """Integrate piecewise linear angular speed using squared positive parts."""
    radius,start,w,s,x,y,p,q,f,speed,turn,when,delta=row['params']
    wt=np.array([w,-w])[:,None,None]*s
    t=TICKS[:,None]/200+row['width'][:,None]*np.linspace(-.5,.5,9)
    def pulse(a):
        return np.maximum(t-a,0.)**2
    if law in ('K','E','L'):
        a,b,d,l,r=(.582,1.418,.09,.855,1.145) if law=='E' else (
            (.012,1.988,0.,.66,1.345) if law=='K' else (.012,1.988,0.,.625,1.375))
        u=(pulse(a)-pulse(a+.008)-pulse(b-.008)+pulse(b))/(.016*(b-a-.008))
        u[t<=a]=0.
        u[t>=b]=1.
        physical=start+wt*(d+u*(np.pi/2-2*d))
        apparent=start+wt*(np.pi/2)*u
        centers=[l,r] if w>0 else [r,l]
        wrong=apparent[::-1]
        max_rate=(np.pi/2-2*d)/(b-a-.008)
    else:
        if law=='S':
            advance=speed*(.72/f*(np.sin(p+f*t)-np.sin(p))+.26*t)
        else:
            advance=speed*(t-(pulse(turn-.06)-pulse(turn+.06))/.12)
        physical=start+wt*advance
        apparent=physical+.055*np.sin(3.65*t+q)+.025*np.sin(7.9*t+p)
        centers=[when,when]
        wrong=apparent+delta
        max_rate=speed
    assert max_rate<1.7 and max_rate*radius<.16 and radius>=.09
    stats['speed_max']=max(stats['speed_max'],float(max_rate))
    B=.15 if law=='L' else .05
    c0=np.asarray(centers)[:,None]
    bad=(t[None,:,0]<=c0+B+1.e-12)&(t[None,:,-1]>=c0-B-1.e-12)
    assert not bad[:,TICKS<=0].any() and not bad[:,-1].any()
    viewed=np.where(bad[...,None],wrong,apparent)
    shift=(x+1j*y+row['shift'][:,0]+1j*row['shift'][:,1])[None,:,None]
    offset=radius*np.exp(1j*viewed)
    return physical[...,4],bad,np.stack([shift+offset,shift-offset],axis=-1)


def reconstruct(row,points,stats):
    """Compute the min over two discs explicitly, integrate signed int64 temporal weights."""
    t=np.arange(-4,5)
    y,x=np.indices((120,160))
    loc=np.array([x.ravel(),y.ravel(),np.ones(x.size)])
    seed=int(row['seed'])
    for c,h in enumerate(row['hom']):
        inv=np.linalg.inv(h)
        projection=inv@loc
        world=(projection[0]+1j*projection[1])/projection[2]
        size=np.sqrt(abs(np.linalg.det(inv)/projection[2]**3))
        span=.07+size
        u,v=world.real,world.imag
        allowed=(u>=points.real.min()-span)&(u<=points.real.max()+span)
        allowed&=(v>=points.imag.min()-span)&(v<=points.imag.max()+span)
        key=np.flatnonzero(allowed)
        col=key%160
        line=key//160
        x0,y0=row['origin'][c]
        target=(col>=x0)&(col<x0+40)&(line>=y0)&(line<y0+40)
        assert 0<=x0<=120 and 0<=y0<=80
        dist=np.minimum(abs(world[key]-points[...,0,None]),abs(world[key]-points[...,1,None]))
        blur=(.07-dist)/size[key]
        weights=np.broadcast_to(40,(len(TICKS),9)).copy()
        skew=weights+row['polarity'][:,None]*(9*(1-2*c))*t
        for level,k in enumerate([1.22,1.65]):
            a=np.clip(.5+blur/k,0.,1.)
            if level:
                a=3*a*a-2*a**3
            count=np.rint(65535*a).astype('i8')
            signal=np.einsum('ftk,wtkp->wftp',np.stack([weights,skew]),count)/(360*65535.)
            assert not signal[...,~target].any()
            image=np.zeros((2,2,len(TICKS),40,40),'u1')
            for i,clock in enumerate(TICKS):
                rng=np.random.default_rng([4516113,seed,int(clock)+200,c])
                intensity=rng.uniform(*[(145,202),(120,218)][level])
                u0=rng.uniform(0,2*np.pi)
                glare=1+[.12,.25][level]*np.cos(col*.42+line*.21+u0)**5
                read=rng.normal(0,[4.,7.5][level],19200)[key]
                q=signal[:,:,i]
                values=np.where(q>0,np.rint(q*(intensity*glare)+read),0.)
                image[:,:,i][:,:,line[target]-y0,col[target]-x0]=values[...,target].clip(0,255)
            same(image,row['values'][:,level,:,:,c])
            stats['images']+=image.size//1600
    stats['groups']+=1


def batch(single,h,params,i,j,v):
    """Pack a selected crop using absolute nonzero locations, independently per camera."""
    raw=single['values'][:,:,i,j]
    buf=raw[:,:,IDS[v]].reshape(-1,40,40)
    k,y,x=np.nonzero(buf)
    origin=np.broadcast_to(single['origin'][:,None,None],(len(h),2,9,2,2)).reshape(-1,2)
    index=x+origin[k,0]+160*(y+origin[k,1])
    counts=(buf!=0).sum((1,2)).reshape(-1,9,2)
    loc,d,q=prior.camera(counts,index,buf[k,y,x],h.repeat(2,0))
    w,p=(single[key][:,IDS[v]].repeat(2,0) for key in ('width','polarity'))
    return loc,prior.gauges(d,q,w,p,params)


def replay(raw,doc,targets,sl,law,model,stats):
    x=raw['values']
    delta=(x[:,0]!=x[:,1]).sum((-1,-2,-3))
    same(delta[...,IDS].sum(-1),targets['different_pixels'][sl])
    for i in (0,1):
        for j in (0,1):
            for v,(name,grid) in enumerate(PLANS.items()):
                idx=(sl,i,j,v)
                loc,rate=batch(raw,raw['hom'],model,i,j,v)
                def take(key):
                    val=doc[key][idx]
                    return val.reshape(-1,*val.shape[2:])
                compare(loc,take('center'),stats,'center')
                compare(rate,take('rate'),stats,'speed_readout')
                result=brute(take('center'),take('rate'),grid,j==1)
                for k,w in result.items():
                    if k in ('scores','axis'):
                        compare(w,take(k),stats,k)
                    elif k=='answer' and law=='L' and i==j==1 and v==3 and sl.start==280:
                        # Post-score numerical discrepancy. Keep BOTH answers visible.
                        # No other method, group, reply, mode or law may disagree.
                        assert name=='spread6' and raw['seed'][15]==1467701401 and raw['keep'][15]
                        rows=slice(30,32)
                        expected=np.zeros_like(w,dtype=bool)
                        expected[rows,0,:]=True
                        same(w!=take(k),expected)
                        assert (w[expected]==0).all() and (take(k)[expected]==1).all()
                        assert not take('feasible')[rows].any() and not take('pairwise')[rows].any()
                        assert not targets['different_pixels'][idx][15]
                        truth=targets['truth'][idx][15]
                        assert set(truth)=={0,1}
                        for value in [w,take(k)]:
                            wrong=value[rows]!=truth[:,None,None]
                            same(wrong.sum(0),np.ones_like(wrong[0],dtype=int))
                        for scores,frozen in [(result['scores'],False),(take('scores'),True)]:
                            s=scores[rows,0]
                            same(s[0],s[1])
                            assert s[0,0]==1000000000009.8365
                            assert s[0,0]-s[0,1]==(np.spacing(1.e12) if frozen else 0.)
                        stats['diagnostic_disagreements']+=int(expected.sum())
                        stats['affected_groups']+=1
                    else:
                        same(w,take(k))
                clean=targets['theta'][sl,v].reshape(-1,9)
                fault=targets['fault'][sl,v].reshape(-1,9)
                unit=np.exp(1j*clean)
                z=loc[:,:,1]-loc[:,:,0]
                observed=z[...,0]+1j*z[...,1]
                a=observed*unit.conj()
                mismatch=abs(np.angle(a*a))*.5
                mismatch[fault]=0
                compare(targets['max_angle_error'][idx].ravel(),mismatch.max(1),stats,'error')
                sign=a[:,[grid.index(0),8]].real<0
                same(sign[:,0]^sign[:,1],targets['truth'][idx].ravel())
                if law=='L' and name=='spread6':
                    m=targets['extended'][sl,i,j].ravel()
                    for h,y in enumerate(take('axis')):
                        items=recover(grid[1:],y[1:],65,1,.005,1.70,.12)['candidates']
                        assert sum(1<<id_ for id_ in items)==m[h]
                stats['episodes']+=len(loc)
                stats['decisions']+=result['answer'].size


def verify(mode,law,g,model):
    label='pixels' if mode=='pixels' else 'paths'
    with np.load(DATA/f'{law}_labels.npz') as f:
        target=dict(f)
    if mode=='paths':
        with np.load(DATA/f'{law}_potential.npz') as f:
            doc=dict(f)
    stats=Counter()
    for j in range(24):
        sl=slice(j*40,j*40+40)
        with np.load(DATA/'bank'/f'{law}_{j:02d}.npz') as f:
            raw=dict(f)
        for key in ['keep','seed']:
            same(raw[key],g[key][sl])
        raw['values'][:,:,:,1]+=raw['values'][:,:,:,0]
        if mode=='pixels':
            for i in range(40):
                r={k:v[i] for k,v in raw.items()}
                rig(int(r['seed']),g['hom'],r)
                theta,bad,obs=poses(law,r,stats)
                index=sl.start+i
                compare(theta[:,IDS].transpose(1,0,2),target['theta'][index],stats,'physical')
                same(bad[:,IDS].transpose(1,0,2),target['fault'][index])
                for a,ids in enumerate(IDS):
                    for world in range(2):
                        u=TICKS[ids[bad[world,ids]]]
                        assert int(np.ptp(u) if u.size else 0)==target['window_span'][index,a,world]
                reconstruct(r,obs,stats)
        else:
            replay(raw,doc,target,sl,law,model,stats)
        del raw
        if (j+1)%6==0:
            print(law,label,j+1,'checked',flush=True)
    if mode=='pixels':
        assert stats['images']==960*2*2*2*len(TICKS)*2
    else:
        assert stats['episodes']==38400 and stats['decisions']==460800
        assert stats['diagnostic_disagreements']==(4 if law=='L' else 0)
        assert stats['affected_groups']==(1 if law=='L' else 0)
    record=dict(mode=label,law=law,bound=BOUND,score=SCORE,statistics=dict(stats))
    path=DATA/f'{law}_{label}.json'
    if path.exists():
        old=json.loads(path.read_bytes())
        for k,r in stats.items():
            if k.endswith('_max'):
                assert abs(old['statistics'][k]-r)<1.e-7
                old['statistics'][k]=r
        assert old==record
    else:
        path.write_bytes((json.dumps(record,indent=2)+'\n').encode())
    print(law,label,stats,flush=True)


if __name__=='__main__':
    args=sys.argv[1:]
    if not __debug__ or len(args) not in [1,2] or args[0] not in ['pixels','paths']:
        raise ValueError('Use pixels or paths with optional K,E,S,R,L')
    design,meter,_=check()
    for name in ([args[1]] if len(args)==2 else MAPS):
        assert name in MAPS
        verify(args[0],name,design,meter)
