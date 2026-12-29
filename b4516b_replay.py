"""B45.16b second computation from poses, raw pixels, and independent path enumeration."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,sys
import numpy as np
import b4514_verify as prior
from b4516b_reference import brute
from itertools import product

ROOT=Path(__file__).resolve().parent/'b45'/'duration'
DATA=ROOT/'trial'
BOUND='7797fcd3426b76685e14feba3bd6b9e6f18203bb90b822cae4b7ae57482b5694'
SCORE='a300fcac503ec60754eb896fbc09e2bf740019072aeadc23cf8812a32a25f600'
PLANS={'even6':[-50,0,57,114,171,229,286,343,400],
       'spread6':[-50,0,100,125,150,250,275,300,400],
       'reserve6':[-50,0,96,124,152,248,276,304,400]}
TICKS=np.array(sorted(set(sum(PLANS.values(),[]))))
IDS=np.searchsorted(TICKS,np.array(list(PLANS.values())))
MAPS=list('JPSRYZ')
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
    assert len(lock['sha256'])==151 and len(result['hashes'])==6
    for name,h in {**lock['sha256'],**result['hashes']}.items():
        locked(DATA/name,h)
    with np.load(DATA/'design.npz') as f:
        g=dict(f)
    same(g['grid'],TICKS)
    same(g['ids'],IDS)
    same(g['limits'],[22000.,8000.,100000.,1.7,.12])
    for b in range(48):
        s=slice(20*b,20*b+20)
        a,v=(np.random.default_rng([4516200,q,b]).permutation(20) for q in (1,2))
        same(g['seed'][s],a+1468300000+100*b)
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
    rng=np.random.default_rng([4516211,seed])
    u=rng.uniform
    vals=[u(.09,.093),u(-np.pi,np.pi),*rng.choice([-1,1],2),*u(-.048,.048,2),
          *u(-np.pi,np.pi,2),u(1.65,2.3),u(1.48,1.68),u(.26,1.74),rng.integers(220000,1780001),rng.choice([-1,1])*u(.6,1.4)]
    same(row['params'],vals)
    rng=np.random.default_rng([4516212,seed])
    same(row['jitter'],rng.integers(-8000,8001,len(TICKS)))
    same(row['polarity'],rng.choice([-1,1],len(TICKS)))
    same(row['shift'],rng.uniform(-.004,.004,(len(TICKS),2)))


def poses(law,row,stats):
    """Separate time accounting from the rendering path. Times are microseconds."""
    radius,start,w,s,x,y,p,q,f,speed,turn,when,delta=row['params']
    wt=np.array([w,-w])[:,None,None]*s
    clock=TICKS*5000
    if law in 'SR':
        clock=clock+row['jitter']
        centers=[int(when),int(when)]
    else:
        x0,x1,a=(550000,760000,10000) if law in 'YZ' else (562500,750000,8000)
        centers=[x0,x1] if w>0 else [x1,x0]
        adjustment={480000:a,500000:a,620000:-a,625000:-a}
        clock=np.array([t+adjustment.get(t,0) for t in clock])
    moment=clock[:,None]+np.arange(-10000,10001,2000)
    t=moment/1.e6
    def pulse(a):
        return np.maximum(t-a,0.)**2
    if law in 'JPYZ':
        u=(pulse(.012)-pulse(.020)-pulse(1.216)+pulse(1.224))/(.016*1.204)
        u[t<=.012]=0.
        u[t>=1.224]=1.
        physical=start+wt*(np.pi/2)*u
        apparent=physical
        wrong=apparent[::-1]
        max_rate=np.pi/2/1.204
    else:
        if law=='S':
            advance=speed*(.72/f*(np.sin(p+f*t)-np.sin(p))+.26*t)
        else:
            advance=speed*(t-(pulse(turn-.06)-pulse(turn+.06))/.12)
        physical=start+wt*advance
        apparent=physical+.055*np.sin(3.65*t+q)+.025*np.sin(7.9*t+p)
        wrong=apparent+delta
        max_rate=speed
    assert max_rate<1.7 and max_rate*radius<.16 and radius>=.09
    stats['speed_max']=max(stats['speed_max'],float(max_rate))
    center=np.asarray(centers)[:,None]
    touch=np.abs(clock[None,:]-center)<=61000
    # Each bin is wholly inside, wholly outside or crosses one end.
    inside=np.clip(51000-abs(moment[None,:,:]-center[...,None]),0,2000)
    overlap=np.clip(61000-abs(clock[None,:]-center),0,22000)
    same(inside.sum(2),overlap)
    assert not touch[:,TICKS<=0].any() and not touch[:,-1].any()
    if law in 'JY':
        inside=2000*np.repeat(touch[...,None],11,axis=2)
    shift=(x+1j*y+row['shift'][:,0]+1j*row['shift'][:,1])[None,:,None]
    def pair(angle):
        offset=radius*np.exp(1j*angle)
        return np.stack([shift+offset,shift-offset],axis=-1)
    return physical[...,5],touch,clock,overlap,inside,np.stack([pair(apparent),pair(wrong)])


def reconstruct(row,points,inside,stats):
    """Compute the min over two discs explicitly, integrate signed int64 temporal weights."""
    t=np.arange(-5,6)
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
        weights=np.tile(130+3*t*t,(len(TICKS),1))
        skew=weights+row['polarity'][:,None]*(33*(1-2*c))*t
        for level,k in enumerate([1.22,1.65]):
            a=np.clip(.5+blur/k,0.,1.)
            if level:
                a=3*a*a-2*a**3
            count=np.rint(65535*a).astype('i8')
            contribution=2000*count[0]+inside[...,None]*(count[1]-count[0])
            signal=np.einsum('ftk,wtkp->wftp',np.stack([weights,skew]),contribution)/(3520000*65535.)
            assert not signal[...,~target].any()
            image=np.zeros((2,2,len(TICKS),40,40),'u1')
            for i,clock in enumerate(TICKS):
                rng=np.random.default_rng([4516213,seed,int(clock)+50,c])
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
    w=np.full((len(loc),9),.022)
    p=single['polarity'][:,IDS[v]].repeat(2,0)
    return loc,prior.gauges(d,q,w,p,params)


def delays(y,t,keep):
    """Least trigger span 2e (in angular units) for each lift parity.

    In a fixed lift all pairs i < j satisfy rate * (time_j-time_i) >=
    abs(angle_j-angle_i)-2*alpha. Keeping clocks in increasing order is
    automatic with our nominal spacing, including worst jitter. Starting at
    nominal times, propagate *all* earlier lower bounds. Earliest times for
    lower bounds shifted by -e all move earlier by e. The maximum overrun
    of these nominal bounds must therefore not exceed 2e. No interval
    propagation of the original algorithm is called.
    """
    result=np.full((len(y),2),np.inf)
    m=np.arange(len(y))
    data=np.column_stack([y[:,0]])
    base=np.zeros_like(data)
    def advance(depth,row,positions,early,budget):
        j=keep[depth]
        a=y[row,j]
        shift=np.rint((positions[:,-1]-a)/np.pi).astype(int)
        # At most the nearest lift and its two neighbors can be reached,
        # since the 2 s horizon with errors permits less than 1.5*pi.
        for lift in (shift-1,shift,shift+1):
            x=a+lift*np.pi
            limit=(early+np.abs(positions-x[:,None])).max(1)-.24
            eta=np.maximum(limit,t[j])
            required=np.maximum(budget,eta-t[j])
            ids=np.flatnonzero(required<=.034+1.e-10)
            if not ids.size:
                continue
            group=row[ids]
            if j==7:
                np.minimum.at(result,(group,lift[ids]%2),required[ids])
            else:
                advance(depth+1,group,np.column_stack([positions[ids],x[ids]]),
                        np.column_stack([early[ids],eta[ids]]),required[ids])
    advance(1,m,data,base,np.zeros(len(y)))
    return result


def duration_stats(doc,stats):
    groups=0
    for v,grid in enumerate(PLANS.values()):
        times=np.array(grid[1:])*5000
        for i,j in product((0,1),repeat=2):
            pos=slice(None),i,j,v
            go=doc['valid'][pos].ravel()
            y=doc['axis'][pos].reshape(-1,9)[go,1:]
            reference=doc['durations2'][pos].reshape(-1,3,2)[go]
            out=np.full((len(y),3,2),9999999,int)
            if not len(y):
                continue
            for drop in product((False,True),repeat=6):
                skip=np.array((False,)+drop+(False,))
                keep=np.flatnonzero(~skip)
                incidence=delays(y,1.70e-6*times,keep)
                length=int(np.ptp(times[skip])) if skip.any() else 0
                for k,e in enumerate((0,8000,10000)):
                    covered=incidence<=2*1.70e-6*e+1.e-10
                    b=2*max(0,length-22000-2*e)
                    out[:,k]=np.where(covered,np.minimum(out[:,k],b),out[:,k])
            same(out,reference)
            flags=(out[:,:,0]<=200000)+2*(out[:,:,1]<=200000)
            same(flags,doc['masks'][pos].reshape(-1,3)[go])
            groups+=len(y)
        print('Duration audit',v+1,'of 3',flush=True)
    stats['duration_inputs']+=groups
    stats['tested_subsets']+=64*groups
    stats['required_durations']+=6*groups


def replay(raw,doc,targets,sl,law,model,stats):
    x=raw['values']
    delta=(x[:,0]!=x[:,1]).sum((-1,-2,-3))
    same(delta[...,IDS].sum(-1),targets['different_pixels'][sl])
    for i,j,v in product(range(2),range(2),range(3)):
        grid=list(PLANS.values())[v]
        idx=sl,i,j,v
        loc,rate=batch(raw,raw['hom'],model,i,j,v)
        def take(key):
            val=doc[key][idx]
            return val.reshape(-1,*val.shape[2:])
        valid=take('valid')
        same(valid,np.isfinite(loc).all((1,2,3))&np.isfinite(rate).all((1,2)))
        if not valid.all():
            loc[~np.isfinite(loc).all((2,3))]=np.array([[-.09,0.],[.09,0.]])
            rate[~valid]=0.
            for key,expected in [('answer',0),('masks',3),('query',2),('durations2',0),
                                 ('price',0),('nominal_price',0),('outer',3),('pairwise',3),('one',3)]:
                assert (take(key)[~valid]==expected).all()
            stats['invalid']+=int((~valid).sum())
        compare(loc,take('center'),stats,'center')
        compare(rate,take('rate'),stats,'speed_readout')
        if valid.any():
            def look(key):
                return take(key)[valid]
            estimated=[]
            for name,alpha,d in [('price',.1336,28),('nominal_price',.12,25)]:
                alt=brute(look('center'),look('rate'),grid,j==1,alpha,d)
                compare(alt['axis'],look('axis'),stats,'axis')
                same(alt['query'],look('query'))
                same(alt['scores'][...,0],look(name)[...,0])
                compare(alt['scores'][...,1],look(name)[...,1],stats,'energy')
                if name=='price':
                    same(alt['one'],look('one'))
                    same(alt['pairwise'],look('pairwise'))
                    same(alt['feasible'],look('outer'))
                    estimated.append(alt['answer'])
                    base=alt['answer'][:,3:4].copy()
                    mask=look('masks')[:,1]
                    base[mask==1]=0
                    base[mask==2]=1
                    estimated.append(base)
                else:
                    same(alt['feasible'],look('masks')[:,0])
                    estimated.append(alt['answer'][:,3:5])
            same(np.concatenate(estimated,axis=1),look('answer'))
        clean=targets['theta'][sl,v].reshape(-1,9)
        fault=targets['fault'][sl,v].reshape(-1,9)
        unit=np.exp(1j*clean)
        z=loc[:,:,1]-loc[:,:,0]
        a=(z[...,0]+1j*z[...,1])*unit.conj()
        mismatch=abs(np.angle(a*a))*.5
        mismatch[fault]=0
        compare(targets['max_error'][idx].ravel(),mismatch.max(1),stats,'error')
        sign=a[:,[1,8]].real<0
        same(sign[:,0]^sign[:,1],targets['truth'][idx].ravel())
        stats['episodes']+=len(loc)
        stats['decisions']+=take('answer').size


def verify(mode,law,g,model):
    label='pixels' if mode=='pixels' else 'paths'
    with np.load(DATA/f'{law}_labels.npz') as f:
        target=dict(f)
    if mode=='paths':
        with np.load(DATA/f'{law}_potential.npz') as f:
            doc=dict(f)
    stats=Counter()
    if mode=='paths':
        duration_stats(doc,stats)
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
                theta,bad,clock,exposure,inside,obs=poses(law,r,stats)
                index=sl.start+i
                compare(theta[:,IDS].transpose(1,0,2),target['theta'][index],stats,'physical')
                same(bad[:,IDS].transpose(1,0,2),target['fault'][index])
                same(clock[IDS],target['actual'][index])
                same(exposure[:,IDS].transpose(1,0,2),target['dwell'][index])
                reconstruct(r,obs,inside,stats)
        else:
            replay(raw,doc,target,sl,law,model,stats)
        del raw
        if (j+1)%6==0:
            print(law,label,j+1,'checked',flush=True)
    if mode=='pixels':
        assert stats['images']==960*2*2*2*len(TICKS)*2
    else:
        assert stats['episodes']==23040 and stats['decisions']==414720
        assert stats['duration_inputs']+stats['invalid']==23040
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
        raise ValueError('Use pixels or paths with optional J,P,S,R,Y,Z')
    design,meter,_=check()
    for name in ([args[1]] if len(args)==2 else MAPS):
        assert name in MAPS
        verify(args[0],name,design,meter)
