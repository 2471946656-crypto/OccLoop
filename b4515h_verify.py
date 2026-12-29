"""Full B45.15h physical replay. No access to the acquisition implementation."""
from pathlib import Path
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch
import json
import numpy as np
import b4513_reference as geom
import b4513_guard_audit as curves
import b4514_verify as audit
from b4514_sensor_check import POINTS,GRID
from b4515c_verify import reconstruct_policy

ROOT=Path(__file__).resolve().parent/'b45'/'sampling'
MEASURE=ROOT.parent/'arrow'
TIMES=np.array([-8,-6,-4,-2,0,6,8,10,16,3,13])/8
ORDER=[[0,1,2,3,4,5,6,7,8],[0,1,2,3,4,9,5,7,8],[0,1,2,3,4,5,7,10,8]]
same=np.testing.assert_array_equal


def audit_positions(raw,law):
    t=TIMES[None,:,None]+raw['width'][:,:,None]*np.linspace(-.5,.5,9)
    r,phi,sign,first,u,v,x,y,dx,dy=raw['parameters'].T[:,:,None,None]
    assert ((.09<=r)&(r<=.093)&(.8<=u)&(u<=1.1)&(.65<=v)&(v<=1.05)).all()
    assert np.isin(np.stack([sign,first]),[-1,1]).all()
    assert ((abs(x)<=.055)&(abs(y)<=.055)&(np.hypot(dx,dy)<=.002)).all()
    assert np.isin(raw['polarity'],[-1,1]).all()
    assert ((raw['width']>=.020)&(raw['width']<=.022)).all()
    for k in ('width','polarity','jitter'):
        same(raw[k][:,9:],np.repeat(raw[k][:,6:7],2,1))
    d=.012
    h=.010
    rate=np.pi/1.864
    def rise(z):
        return np.where(z<=0,0.,np.where(z<h,z*z/(2*h),z-h/2))
    def pulse(l,b):
        span=b-l-2*d
        elapsed=t-l-d
        remain=b-d-t
        return np.where(elapsed<span/2,rise(elapsed),span-h-rise(remain))
    zero=0 if law=='E' else 1
    at=.75 if law=='E' else 1.25
    before=-u*rise(-d-t)
    if law=='D':
        before=u*(1-d-h/2-rise(1-d-t))
    elif law=='Z':
        before+=u*pulse(0,1)
    common=before+v*rise(t-zero-1-d)
    diff=(pulse(zero,at)+pulse(at,zero+1))*rate
    start=5 if law=='E' else 7
    np.testing.assert_allclose(diff[:,start,0],diff[:,start,-1],atol=1e-14,rtol=0)
    np.testing.assert_allclose(diff[:,8],np.pi/2,atol=1e-14,rtol=0)
    turns=np.stack([first,-first],axis=1)
    angles=phi[:,None]+sign[:,None]*(common[:,None]+diff[:,None]*turns)
    mid=(x+1j*y+t*(dx+1j*dy))[:,None]
    z=r[:,None]*np.exp(1j*angles)
    actual=np.stack([mid+z,mid-z],axis=-1)
    np.testing.assert_allclose(actual[:,:,:,4],raw['actual'][...,0]+1j*raw['actual'][...,1],atol=2e-14,rtol=0)
    velocity=np.angle(z[:,:,:,-1]/z[:,:,:,0])/raw['width'][:,None]
    np.testing.assert_allclose(velocity,raw['target'],atol=3.e-12,rtol=0)
    speed=r*rate+np.hypot(dx,dy)
    assert (speed<=.16).all() and rate<=1.70 and (2*r>=.14).all()
    expected=np.column_stack([speed.ravel(),(2*r).ravel(),(r*np.hypot(100*rate,rate**2)).ravel(),
                              np.full(len(r),rate),np.full(len(r),100*rate)])
    np.testing.assert_allclose(expected,raw['envelope'],atol=1.e-12,rtol=0)
    hit=raw['rotation']
    assert (np.count_nonzero(hit,axis=-1)==1).all()
    assert ((abs(hit[:,:,start])>=.60)&(abs(hit[:,:,start])<=1.40)).all()
    expected=sign.ravel()[:,None]*(float(law!='E')-turns[:,:,0,0]*diff[:,start,4,None])
    np.testing.assert_allclose(expected,hit[:,:,start],rtol=0,atol=2.e-14)
    oriented=z*np.exp(1j*hit[:,:,:,None])
    center=mid+(raw['jitter'][...,0]+1j*raw['jitter'][...,1])[:,None,:,None]
    return np.stack([center+oriented,center-oriented],axis=-1)


def render(raw,law):
    pos=audit_positions(raw,law)
    c=raw['counts']
    data=np.zeros((c.size,19200),'u1')
    data[np.repeat(np.arange(c.size),c.ravel()),raw['index']]=raw['pixels']
    assert np.count_nonzero(data)==len(raw['pixels'])
    img=data.reshape(*c.shape,19200)
    for i,seed in enumerate(raw['seed']):
        for j,h in enumerate(raw['hom'][i]):
            inv=np.linalg.inv(h)
            x,y,z=inv@POINTS
            xy=(x+1j*y)/z
            sigma=np.sqrt(abs(np.linalg.det(inv)/z**3))*1.22
            for slot in range(11):
                pts=pos[i,:,slot]
                dist=np.min(abs(xy-pts[:,4,:,None]),axis=(0,1))
                active=dist<=.07+sigma.max()/2+.08*raw['width'][i,slot]+1.e-10
                base=img[i,:,slot,j]
                assert not base[:,~active].any()
                r=np.min(abs(xy[active]-pts[...,None]),axis=2)
                gray=np.rint(65535*np.clip(.5+(.07-r)/sigma[active],0.,1.)).astype('i8')
                slope=9*int(raw['polarity'][i,slot])*(1-2*j)
                value=(40*gray.sum(1)+slope*(gray*np.arange(-4,5)[None,:,None]).sum(1))/(360*65535.)
                rng=np.random.default_rng([451406,int(seed),slot if slot<9 else 6,j])
                gain=rng.uniform(145,202)
                u,v=GRID[:,active]
                variation=.12*np.cos(.42*u+.21*v+rng.uniform(0,2*np.pi))**5
                noise=rng.normal(0.,4.,19200)[active]
                result=np.where(value>0,np.rint(value*gain*(1+variation)+noise),0.)
                same(result.clip(0,255).astype('u1'),base[:,active])
    return img


def references(raw,images,d,j,sl,model,ties,stats):
    idx=ORDER[j]
    shape=(-1,9,2)
    for offset in range(0,40,8):
        s=slice(offset,offset+8)
        take=slice(sl+offset,sl+offset+8)
        def flat(k):
            x=d[k][take,j]
            return x.reshape(-1,*x.shape[2:])
        frames=images[s][:,:,idx].reshape(-1,19200)
        row,pix=np.nonzero(frames)
        c=np.bincount(row,minlength=len(frames)).reshape(shape)
        x,delta,q=audit.camera(c,pix,frames[row,pix],raw['hom'][s].repeat(2,0))
        v=audit.gauges(delta,q,raw['width'][s][:,idx].repeat(2,0),
                       raw['polarity'][s][:,idx].repeat(2,0),model)
        for k,a,tol in [('center',x,1.e-11),('reading',v,1.e-10)]:
            gap=float(abs(flat(k)-a).max())
            assert gap<tol
            stats[k+'_gap']=max(gap,stats[k+'_gap'])
        x=flat('center')
        def target(k):
            data=raw[k][s][:,:,idx]
            return data.reshape(-1,*data.shape[2:])
        actual=target('actual')
        fault=target('rotation')
        same(target('target'),flat('target'))
        y,compatible,intended,worst=audit.labels(x,actual,fault)
        same(y,flat('truth'))
        same(compatible,flat('true_paths'))
        same(intended,flat('intended'))
        same(abs(fault).argmax(1)-4,flat('fault'))
        np.testing.assert_allclose(worst,flat('max_error'),atol=1.e-13,rtol=0)
        assert (worst<=.02).all() and not flat('bad_input').any()
        with ExitStack() as stack:
            for mod in [geom,curves,audit]:
                stack.enter_context(patch.object(mod,'T',TIMES[idx]))
            cuts,features,available=geom.rescreen(x)
            same(cuts,flat('cuts'))
            same(available,flat('available'))
            assert available.all()
            policy=reconstruct_policy(x,cuts,features,flat('reading'),model,ties)
        for k,a in policy.items():
            same(a,flat(k))
            stats[k]+=a.size
        stats['packets']+=len(y)
        stats['paths']+=cuts.size


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    bound=json.loads((ROOT/'bound.json').read_bytes())
    report=json.loads((ROOT/'results.json').read_bytes())
    assert audit.file_hash(ROOT/'bound.json')==report['bound']
    for base,index in [(ROOT,bound['sha256']),(ROOT,report['labels']),(MEASURE,bound['meter'])]:
        for k,h in index.items():
            assert audit.file_hash(base/k)==h
    model,ties=[json.loads((MEASURE/(k+'.json')).read_bytes()) for k in ('model','ties')]
    stats=Counter()
    with np.load(ROOT/'design.npz') as grid:
        same(TIMES,grid['stamps'])
        same(ORDER,grid['select'])
        for k in 'EDZ':
            with np.load(ROOT/(k+'_potential.npz')) as v,np.load(ROOT/(k+'_labels.npz')) as y:
                d={**dict(v),**dict(y)}
            for j in range(16):
                sl=slice(40*j,40*(j+1))
                with np.load(ROOT/'bank'/f'{k}_{j:02d}.npz') as f:
                    raw=dict(f)
                for field in ['seed','keep']:
                    same(raw[field],grid[field][sl])
                images=render(raw,k)
                same(d['different_pixels'][sl],(images[:,0]!=images[:,1]).sum((-1,-2)))
                stats['images']+=images.size//19200
                stats['gray']+=images.size
                for clock in range(3):
                    references(raw,images,d,clock,40*j,model,ties,stats)
                del images
            print(k,dict(stats),flush=True)
    assert stats['images']==84480 and stats['gray']==1622016000 and stats['packets']==11520
    output=dict(source=audit.file_hash(ROOT/'results.json'),bound=report['bound'],counts=dict(stats))
    path=ROOT/'replay.json'
    if path.exists():
        assert json.loads(path.read_bytes())==output
    else:
        path.write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8',newline='\n')


if __name__=='__main__':
    main()
