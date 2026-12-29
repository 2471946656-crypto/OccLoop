"""Alternate trajectory, camera, development and path reconstruction for B45.15i."""
from collections import Counter
from pathlib import Path
import sys
import json
import numpy as np
import b4514_verify as audit
from b4514_sensor_check import POINTS,GRID
from b4515h_verify import TIMES, references
import b4515i_calcheck as cal

ROOT=Path(__file__).resolve().parent/'b45'/'onset'
MEASURE=ROOT.parent/'arrow'
same=np.testing.assert_array_equal


def audit_positions(raw,law):
    law=law[0]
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
    zero=0 if law in 'EF' else 1
    at=.75 if law in 'EF' else 1.25
    before=-u*rise(-d-t)
    if law=='F':
        tau=np.clip((-t-.04)/.16,0.,1.)
        before-=.017*u*tau**2*(3-2*tau)
        assert (u*(1+.017*1.5/.16)<rate).all() and (6*.017*u/.16**2<100*rate).all()
    if law=='D':
        before=u*(1-d-h/2-rise(1-d-t))
    elif law=='Z':
        before+=u*pulse(0,1)
    common=before+v*rise(t-zero-1-d)
    diff=(pulse(zero,at)+pulse(at,zero+1))*rate
    start=5 if law in 'EF' else 7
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
    expected=sign.ravel()[:,None]*(float(law not in 'EF')-turns[:,:,0,0]*diff[:,start,4,None])
    np.testing.assert_allclose(expected,hit[:,:,start],rtol=0,atol=2.e-14)
    oriented=z*np.exp(1j*hit[:,:,:,None])
    center=mid+(raw['jitter'][...,0]+1j*raw['jitter'][...,1])[:,None,:,None]
    return np.stack([center+oriented,center-oriented],axis=-1)


def project(raw,pos,img,transfer,flat=None):
    """Reconstruct signed and uniform exposures in the same optical support."""
    for i,seed in enumerate(raw['seed']):
        for j,h in enumerate(raw['hom'][i]):
            inv=np.linalg.inv(h)
            x,y,z=inv@POINTS
            xy=(x+1j*y)/z
            sigma=np.sqrt(abs(np.linalg.det(inv)/z**3))*(1.65 if transfer else 1.22)
            for slot in range(img.shape[2]):
                pts=pos[i,:,slot]
                dist=np.min(abs(xy-pts[:,4,:,None]),axis=(0,1))
                active=dist<=.07+sigma.max()/2+.08*raw['width'][i,slot]+1.e-10
                base=img[i,:,slot,j]
                assert not base[:,~active].any()
                r=np.min(abs(xy[active]-pts[...,None]),axis=2)
                intensity=np.clip(.5+(.07-r)/sigma[active],0.,1.)
                if transfer:
                    intensity=intensity**2*(3-2*intensity)
                gray=np.rint(65535*intensity).astype('i8')
                slope=9*int(raw['polarity'][i,slot])*(1-2*j)
                pixsum=40*gray.sum(1)
                temporal=slope*(gray*np.arange(-4,5)[None,:,None]).sum(1)
                rng=np.random.default_rng([451406,int(seed),slot if slot<9 else 6,j])
                gain=rng.uniform(120,218) if transfer else rng.uniform(145,202)
                u,v=GRID[:,active]
                variation=(.25 if transfer else .12)*np.cos(.42*u+.21*v+rng.uniform(0,2*np.pi))**5
                noise=rng.normal(0.,7.5 if transfer else 4.,19200)[active]
                def quantize(x):
                    value=x/(360*65535.)
                    result=np.where(value>0,np.rint(value*gain*(1+variation)+noise),0.)
                    return result.clip(0,255).astype('u1')
                same(quantize(pixsum+temporal),base[:,active])
                if flat is not None and slot==4:
                    value=flat[i,j].ravel()
                    assert not value[~active].any()
                    same(quantize(pixsum),np.tile(value[active],(len(base),1)))


def prefix_features(images,d,model):
    idx=[0,1,2,3,4,4,4,4,4]
    chunks=[]
    for i in range(0,len(images),8):
        rows=slice(i,i+8)
        flat=images[rows][:,idx].reshape(-1,19200)
        a,b=np.nonzero(flat)
        counts=np.bincount(a,minlength=len(flat)).reshape(-1,9,2)
        loc,delta,quality=audit.camera(counts,b,flat[a,b],d['hom'][rows])
        z=audit.gauges(delta,quality,d['width'][rows][:,idx],d['polarity'][rows][:,idx],model)
        diff=loc[:,:5,1]-loc[:,:5,0]
        angle=np.unwrap(np.angle((diff[:,:,0]+1j*diff[:,:,1])**2),axis=1)/2
        rate,intercept=np.polyfit(np.array([-.25,-.5,-.75,-1]),angle[:,3::-1].T,1)
        q=z[:,4]
        chunks.append(np.column_stack([q[:,8],q[:,:8],np.median(q[:,:8],axis=1),
                                       4*(angle[:,4]-angle[:,3]),rate,angle[:,4]-intercept]))
    return np.concatenate(chunks)


def development(model,stats):
    cal.check()
    with np.load(ROOT/'development.npz') as f:
        features=f['x']
    for j in range(8):
        with np.load(ROOT/'dev'/f'prefix_{j:02d}.npz') as f:
            raw=dict(f)
        t=TIMES[None,:5,None]+raw['width'][:,:,None]*np.linspace(-.5,.5,9)
        r,phi,sign,first,u,v,x,y,dx,dy=raw['parameters'].T[:,:,None,None]
        # For these five exposures E is either in uniform rotation or stopped.
        stopped=np.minimum(0.,t+.017)
        angles=phi[:,None]+sign[:,None]*u[:,None]*np.stack([stopped,t],axis=1)
        orbit=r[:,None]*np.exp(1j*angles)
        jitter=(raw['jitter'][...,0]+1j*raw['jitter'][...,1])[...,None]
        mid=(x+1j*y+t*(dx+1j*dy)+jitter)[:,None]
        pos=np.stack([mid+orbit,mid-orbit],axis=-1)
        img=raw['gray'].swapaxes(0,1).reshape(40,2,5,2,19200)
        project(raw,pos,img,False)
        for i in (0,1):
            observed=prefix_features(img[:,i],raw,model)
            cal.close(observed,features[i,40*j:40*(j+1)])
        stats['development']+=img.size//19200


def render(raw,law,d,offset,model,stats):
    pos=audit_positions(raw,law)
    img=dense(raw)
    project(raw,pos,img,law.endswith('T'),raw['flat'])
    history=img[:,0,:5].copy()
    for key in ['features','flat_features']:
        if key=='flat_features':
            history[:,4]=raw['flat'].reshape(-1,2,19200)
        delta=abs(prefix_features(history,raw,model)-d[key][offset:offset+40])
        assert delta.max()<2.e-11
        stats[key+'_gap']=max(stats[key+'_gap'],float(delta.max()))
    stats['flat']+=raw['flat'].size//19200
    stats['images']+=img.size//19200
    return img


def frozen():
    bound=json.loads((ROOT/'bound.json').read_bytes())
    h=audit.file_hash(ROOT/'bound.json')
    assert h=='61987765eae34c967b67c35d903d9c50c31f9a2eaa99681ec20008f1be83c399'
    for base,index in [(ROOT,bound['sha256']),(MEASURE,bound['meter'])]:
        for k,expected in index.items():
            assert audit.file_hash(base/k)==expected
    model,ties=[json.loads((MEASURE/(k+'.json')).read_bytes()) for k in ('model','ties')]
    return h,model,ties


def dense(raw):
    n=raw['counts']
    a=np.zeros((n.size,19200),dtype='u1')
    a[np.repeat(np.arange(n.size),n.ravel()),raw['index']]=raw['pixels']
    assert np.count_nonzero(a)==len(raw['pixels'])
    return a.reshape(*n.shape,19200)


def verify_part(optics):
    name,model,ties=frozen()
    stats=Counter()
    output=dict(bound=name)
    if optics:
        development(model,stats)
        print('Development camera replay',stats['development'],flush=True)
        path=ROOT/'optical.json'
    else:
        assert json.loads((ROOT/'optical.json').read_bytes())['bound']==name
        report=json.loads((ROOT/'results.json').read_bytes())
        assert name==report['bound']
        for key,h in report['labels'].items():
            assert audit.file_hash(ROOT/key)==h
        output['source']=audit.file_hash(ROOT/'results.json')
        output['optical']=audit.file_hash(ROOT/'optical.json')
        path=ROOT/'replay.json'
    with np.load(ROOT/'design.npz') as grid:
        same(TIMES,grid['stamps'])
        for k in ['E','F','D','Z','FT','DT']:
            with np.load(ROOT/(k+'_potential.npz')) as v:
                d={field:v[field] for field in ('features','flat_features')} if optics else dict(v)
            if not optics:
                with np.load(ROOT/(k+'_labels.npz')) as y:
                    d.update(dict(y))
            for j in range(18):
                sl=slice(40*j,40*j+40)
                with np.load(ROOT/'bank'/f'{k}_{j:02d}.npz') as f:
                    raw=dict(f)
                for field in ['seed','keep']:
                    same(raw[field],grid[field][sl])
                if optics:
                    render(raw,k,d,40*j,model,stats)
                else:
                    images=dense(raw)
                    same(d['different_pixels'][sl],(images[:,0]!=images[:,1]).sum((-1,-2)))
                    for clock in range(3):
                        references(raw,images,d,clock,40*j,model,ties,stats)
                    del images
            print(k,dict(stats),flush=True)
    if optics:
        assert (stats['development'],stats['images'],stats['flat'])==(6400,190080,8640)
        stats['gray']=sum(stats[k] for k in ('development','images','flat'))*19200
    else:
        assert (stats['packets'],stats['paths'],stats['potential'])==(25920,622080,777600)
    output['counts']=dict(stats)
    if path.exists():
        recorded=json.loads(path.read_bytes())
        for k in stats:
            if k.endswith('_gap'):
                assert recorded['counts'][k]<1.e-10 and stats[k]<1.e-10
                recorded['counts'][k]=stats[k]
        assert recorded==output
    else:
        path.write_text(json.dumps(output,indent=2)+'\n',encoding='utf8',newline='\n')


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['optics'],['paths']):
        raise RuntimeError('Enable assertions. Optionally choose optics or paths.')
    if sys.argv[1:]!=['paths']:
        verify_part(True)
    if sys.argv[1:]!=['optics']:
        verify_part(False)
