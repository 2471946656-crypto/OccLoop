"""Independent optical replay, partial-area fit and path audit for B45.15j."""
from collections import Counter
import json
import sys
import numpy as np
import b4514_verify as audit
import b4515i_verify as parent
from b4515i_verify import (dense,project,prefix_features,TIMES,MEASURE,references,same)
import b4515j_calcheck as cal

ROOT=cal.ROOT


def starting(frames,hom):
    images=np.repeat(frames[:,None],9,axis=1).reshape(-1,19200)
    row,index=np.nonzero(images)
    counts=np.bincount(row,minlength=len(images)).reshape(-1,9,2)
    center,_,_=audit.camera(counts,index,images[row,index],hom)
    return center[:,0,:,0]+1j*center[:,0,:,1]


def edge_estimates(frames,hom):
    """Complex centers, transposed patch traversal, explicit 2x2 normal-equation inversion."""
    n=len(frames)
    initial=starting(frames,hom)
    unit=np.stack([initial.real,initial.imag,np.ones_like(initial.real)],1)
    center=hom@unit[:,None]
    ix,iy=np.mgrid[-8:9,-8:9].reshape(2,-1)
    a,b=(np.rint(center[:,:,i]/center[:,:,2]).astype(int)[...,None]+p for i,p in enumerate((ix,iy)))
    assert 0<=a.min() and a.max()<160 and 0<=b.min() and b.max()<120
    pixel=frames.reshape(2*n,19200)[np.arange(2*n)[:,None,None],(b*160+a).reshape(-1,2,289)]
    sensor=np.stack([a,b,np.ones_like(a)],2).reshape(n,2,3,-1)
    mapped=np.linalg.solve(hom,sensor).reshape(n,2,3,2,289)
    denom=mapped[:,:,2]
    raw=(mapped[:,:,0]+1j*mapped[:,:,1])/denom
    radius=np.sqrt(1/abs(np.linalg.det(hom)[:,:,None,None]*denom**3))
    valid=abs(raw-initial[:,None,:,None])<=abs(raw-initial[:,None,::-1,None])
    rel=(raw-initial[:,None,:,None])/.07
    core=valid&(abs(rel)<.65)
    assert core.sum(-1).min()>=3
    gray=pixel.reshape(core.shape)
    gain=np.array([np.median(z[q]) for z,q in zip(gray.reshape(-1,578),core.reshape(-1,578))])
    intensity=gray/gain.reshape(n,2,1,1)
    x=np.stack([np.ones_like(rel.real),rel.real,rel.imag],-1)
    m=x*core[...,None]
    adj=np.swapaxes(m,-2,-1)
    cov=adj@m+np.diag([1.,3.,3.])
    w=np.linalg.inv(cov)@adj@(intensity-1)[...,None]
    plane=(x@w)[...,0].clip(-.30,.30)
    v=np.stack([intensity,intensity/(1+plane)],1)[:,:,None]
    width=np.array([1.,1.3,1.6,1.9])[None,None,:,None,None,None]*radius[:,None,None]
    maxstep=np.median(radius,-1)[:,None,None]*.25
    c=np.broadcast_to(initial[:,None,None,None],(n,2,4,2,2)).copy()
    for _ in range(4):
        diff=raw[:,None,None]-c[...,None]
        r=abs(diff).clip(min=1.e-10)
        mask=valid[:,None,None]&(abs(r-.07)<width*.5)
        err=v-.5+(r-.07)/width
        weight=.0144*mask/(.0144+err**2)
        j=diff/r/width
        xx=np.sum(j.real*j.real*weight,-1)+.001
        yy=np.sum(j.imag*j.imag*weight,-1)+.001
        xy=np.sum(j.real*j.imag*weight,-1)
        g=np.sum(j*(weight*err),-1)
        update=((yy*g.real-xy*g.imag)+1j*(xx*g.imag-xy*g.real))/(xx*yy-xy*xy)
        c+=update*np.minimum(1.,maxstep/abs(update).clip(min=1.e-12))
    return c.reshape(n,8,2,2)


def check_edge(img,raw,p,q,stats):
    for i in range(0,len(img),8):
        part=slice(i,i+8)
        z=edge_estimates(img[part],raw['hom'][part])
        axis=z[...,1]-z[...,0]
        velocity=np.angle(axis[:,:,0]/axis[:,:,1])*raw['polarity'][part,4,None]*8/(3*raw['width'][part,4,None])
        velocity=velocity.clip(-2.,2.)
        for name,err in [('edge_center_gap',abs(z-(p[part,...,0]+1j*p[part,...,1]))),
                         ('edge_rate_gap',abs(velocity-q[part]))]:
            peak=float(err.max())
            assert peak<1.e-9,(name,peak)
            stats[name]=max(peak,stats[name])
        stats['estimated_centers']+=z.size


def development(model,stats):
    cal.check()
    for j in range(8):
        with np.load(cal.old.ROOT/'dev'/f'prefix_{j:02d}.npz') as f:
            raw=dict(f)
        with np.load(ROOT/'dev'/f'edge_{j:02d}.npz') as f:
            saved=dict(f)
        same(raw['seed'],saved['seed'])
        t=TIMES[None,:5,None]+raw['width'][:,:,None]*np.linspace(-.5,.5,9)
        r,phi,sign,first,u,v,x,y,dx,dy=raw['parameters'].T[:,:,None,None]
        stopped=np.minimum(0.,t+.017)
        angles=phi[:,None]+sign[:,None]*u[:,None]*np.stack([stopped,t],axis=1)
        orbit=r[:,None]*np.exp(1j*angles)
        jitter=(raw['jitter'][...,0]+1j*raw['jitter'][...,1])[...,None]
        mid=(x+1j*y+t*(dx+1j*dy)+jitter)[:,None]
        pos=np.stack([mid+orbit,mid-orbit],axis=-1)
        for i in (0,1):
            frames=raw['gray'][i].reshape(40,5,2,19200).copy()
            flat=saved['flat'][i]
            project(raw,pos[:,i:i+1],frames[:,None],False,flat)
            for field,ck in [('ramp','centers'),('uniform','flat_centers')]:
                if field=='uniform':
                    frames[:,4]=flat.reshape(40,2,19200)
                observed=prefix_features(frames,raw,model)
                cal.close(observed,saved[field][i,:,:13])
                check_edge(frames[:,4],raw,saved[ck][i],saved[field][i,:,13:],stats)
        stats['development']+=raw['gray'].size//19200
        stats['flat_development']+=saved['flat'].size//19200


def render(raw,k,d,offset,model,stats):
    frames=parent.render(raw,k,d,offset,model,stats)
    sl=slice(offset,offset+40)
    check_edge(frames[:,0,4],raw,d['edge_centers'][sl],d['extra'][sl],stats)
    check_edge(raw['flat'],raw,d['flat_centers'][sl],d['flat_extra'][sl],stats)


def frozen():
    bound=json.loads((ROOT/'bound.json').read_bytes())
    h=audit.file_hash(ROOT/'bound.json')
    assert h=='8107d4bca3e37ff12cba8d3a30e08db25c3c7c84c7136ef8cd3477450404f9f1'
    for base,index in [(ROOT,bound['sha256']),(MEASURE,bound['meter'])]:
        for k,expected in index.items():
            assert audit.file_hash(base/k)==expected
    model,ties=[json.loads((MEASURE/(k+'.json')).read_bytes()) for k in ('model','ties')]
    return h,model,ties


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
        for k in ['F','D','FT','DT']:
            with np.load(ROOT/(k+'_potential.npz')) as v:
                d={field:v[field] for field in ('features','flat_features','edge_centers','flat_centers','extra','flat_extra')} if optics else dict(v)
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
        assert (stats['development'],stats['images'],stats['flat'])==(6400,126720,5760)
        assert stats['flat_development']==1280 and stats['estimated_centers']==225280
        stats['gray']=sum(stats[k] for k in ('development','flat_development','images','flat'))*19200
    else:
        assert (stats['packets'],stats['paths'],stats['potential'])==(17280,414720,518400)
    output['counts']=dict(stats)
    if path.exists():
        recorded=json.loads(path.read_bytes())
        for k in stats:
            if k.endswith('_gap'):
                assert recorded['counts'][k]<1.e-9 and stats[k]<1.e-9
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
