"""Independent spectral rendering, white balance and residual audit. No decision thresholds."""
from collections import Counter
from hashlib import sha256
import json
import numpy as np
import b4514_verify as audit
import b4515i_verify as base
from b4515j_verify import starting,edge_estimates
from b4515k_verify import features
import b4515k_calcheck as cal
import b4515l_verify as whole
import b4515m_calcheck as local

ROOT=local.ROOT
same=np.testing.assert_array_equal
X,Y=base.GRID.astype(int)
CFA=np.array([[[0,1],[1,2]],[[1,0],[2,1]]])
PLANE=CFA[:,Y%2,X%2]


def parameters(seed):
    rng=np.random.default_rng([451631,int(seed)])
    out=[]
    for j in range(2):
        u,v,r,b,theta,length=rng.random(6)
        z=(.04+.08*length)*np.exp(1j*(2*theta-1)*np.pi)
        out.append([.05+.15*u,.025+.095*v,.9+.2*r,.88+.24*b,z.real,z.imag])
    return np.array(out)


def single(seed,pos,h,cam,p,param,degraded=False,slope=0j):
    """Direct per-tap integration with complex displacement. Three single-exposure modes."""
    ambient,leak,red,blue,sx,sy=param
    sign=np.where(PLANE[cam]==1,-1.,1.)
    center=X+1j*Y
    location=center-sign*((sx+1j*sy)+slope*(center-(79.5+59.5j)))
    z=np.linalg.inv(h)
    x,y,w=z@np.stack([location.real,location.imag,np.ones_like(X)])
    plane=(x+1j*y)/w
    span=np.sqrt(np.abs(np.linalg.det(z)/w**3))*(1.65 if degraded else 1.22)
    mask=abs(plane-pos[:,4,:,None]).min((0,1))<.071+span.max()+.003
    radii=abs(plane[mask]-pos[...,None]).min(2)
    cover=np.clip(.5+(.070-radii)/span[mask],0.,1.)
    if degraded:
        cover=(3-2*cover)*cover**2
    levels=np.rint(cover*65535)
    command=p*9*np.arange(-4,5)[:,None]
    mix=np.array([1-leak,leak])*(1-ambient)
    led=command*sign[mask]
    coded=(40+led)*mix[0]+(40-led)*mix[1]+40*ambient
    white=np.broadcast_to(40+command*(1-2*cam),led.shape)
    kernels=np.stack([coded,white,np.full_like(led,40)])
    assert kernels.min()>0
    np.testing.assert_allclose(kernels.sum(1),360.,rtol=0.,atol=3.e-13)
    dose=np.einsum('ljp,cjp->lcp',kernels,levels)/(360*65535.)
    rng=np.random.default_rng([451406,int(seed),4,cam])
    lum=rng.uniform(120,218) if degraded else rng.uniform(145,202)
    stripes=np.cos(.42*X[mask]+.21*Y[mask]+rng.uniform(0,2*np.pi))**5
    lum=lum*(1+(.25 if degraded else .12)*stripes)
    light=lum*np.array([red,1,blue])[PLANE[cam,mask]]
    noise=rng.normal(0.,7.5 if degraded else 4.,19200)[mask]
    data=np.rint(dose*light+noise)
    out=np.zeros((*dose.shape[:2],19200),'u1')
    out[:,:,mask]=np.where(dose>0.,data,0).clip(0,255).astype('u1')
    return out


def balance(frames,hom):
    """Recover channel medians by exhaustive pixel search, outside the fitted patch machinery."""
    n=len(frames)
    c=starting(frames,hom)
    read=frames.reshape(n,2,19200)
    level=np.zeros((n,2,3))
    for i in range(n):
        for j in range(2):
            x,y,z=np.linalg.solve(hom[i,j],base.POINTS)
            site=(x+1j*y)/z
            ok=(np.abs(site-c[i,:,None]).min(0)<.65*.070)
            for k in range(3):
                values=read[i,j,ok&(PLANE[j]==k)]
                assert len(values)>=2
                level[i,j,k]=np.median(values)
    gain=level/level[:,:,1:2]
    factors=np.take_along_axis(gain,PLANE[None],axis=2)
    restored=np.rint(read/factors).clip(0,255).astype('u1')
    return restored.reshape(n,2,120,160),gain

def residuals(frames,hom,lag,stats):
    """Schur elimination of the shared columns after separate three-column QR projections."""
    n=len(frames)
    initial=starting(frames,hom)
    centers=edge_estimates(frames,hom)
    stats['local_centers']+=centers.size
    unit=np.stack([initial.real,initial.imag,np.ones_like(initial.real)],axis=1)
    pixel=hom@unit[:,None]
    grid=np.mgrid[-8:9,-8:9].reshape(2,-1)
    u,v=(np.rint(pixel[:,:,a]/pixel[:,:,2]).astype(int)[...,None]+grid[a] for a in (0,1))
    y=frames.reshape(n*2,-1)[np.arange(n*2)[:,None,None],(u+160*v).reshape(n*2,2,-1)]
    coord=np.stack([u,v,np.ones_like(u)],axis=2).reshape(n,2,3,-1)
    mapped=np.linalg.solve(hom,coord).reshape(n,2,3,2,-1)
    z=mapped[:,:,2]
    point=(mapped[:,:,0]+1j*mapped[:,:,1])/z
    scale=(abs(np.linalg.det(hom)[:,:,None,None]*z**3))**(-.5)
    allowed=abs(point-initial[:,None,:,None])<=abs(point-initial[:,None,::-1,None])
    rel=(point-initial[:,None,:,None])/.07
    core=allowed&(abs(rel)<.65)
    gray=y.reshape(core.shape)
    gain=np.array([np.median(row[mask]) for row,mask in zip(gray.reshape(-1,578),core.reshape(-1,578))])
    level=gray/gain.reshape(n,2,1,1)
    x=np.stack([np.ones_like(rel.real),rel.real,rel.imag],-1)
    adj=np.swapaxes(x*core[...,None],-2,-1)
    w=np.linalg.solve(adj@x+np.diag([1.,3.,3.]),adj@(level-1)[...,None])
    plane=(x@w)[...,0].clip(-.30,.30)
    val=np.stack([level,level/(1+plane)],1)[:,:,None]
    width=np.array([1.,1.3,1.6,1.9])[None,None,:,None,None,None]*scale[:,None,None]
    c=centers.reshape(n,2,4,2,2)
    sep=point[:,None,None]-c[...,None]
    radius=abs(sep).clip(min=1.e-10)
    mask=allowed[:,None,None]&(abs(radius-.07)<width*.5)
    err=val-.5+(radius-.07)/width
    wroot=mask*.12/np.hypot(.12,err)
    gradient=sep/(radius*width)
    angular=1j*(c-c[...,::-1])*.25*lag[:,None,None,None,None]
    phase=(-1.)**(u+v)*np.array([1.,-1.])[None,:,None,None]
    code=(angular[...,None]*gradient.conj()).real*phase[:,None,None]
    design=np.stack([gradient.real,gradient.imag],axis=-1)*np.median(scale,axis=-1)[:,None,None,:,:,None,None]
    m=np.concatenate([design,np.ones((*code.shape,1))],axis=-1)
    y=np.stack([code,err],axis=-1)*wroot[...,None]
    inv=np.linalg.inv(hom)
    change=[]
    for axis_id in (0,1):
        du=inv[:,:,0,axis_id]+1j*inv[:,:,1,axis_id]
        dz=inv[:,:,2,axis_id]
        d=(du[...,None,None]-point*dz[...,None,None])/z
        change.append(wroot*(gradient.conj()*d[:,None,None]).real*((-1.)**(u+v))[:,None,None])
    extra=np.stack(change,-1)
    a=m*wroot[...,None]
    reg=np.broadcast_to(1.e-4*np.eye(3),(*m.shape[:-2],3,3))
    q,_=np.linalg.qr(np.concatenate([a,reg],axis=-2),mode='reduced')
    q=q[...,:-3,:]
    diff=y-q@(np.swapaxes(q,-2,-1)@y)
    f=extra-q@(np.swapaxes(q,-2,-1)@extra)
    # Solve the two shared coefficients after eliminating local center and offset.
    a=extra.reshape(n,16,578,2).swapaxes(2,3)
    reduced=f.reshape(n,16,578,2)
    lhs=a@reduced
    rhs=a@diff.reshape(n,16,578,2)
    common=reduced@np.linalg.solve(lhs+1.e-8*np.eye(2),rhs)
    clean=diff-common.reshape(diff.shape)
    def moments(v):
        t=v.reshape(n,16,-1,2)
        gram=np.swapaxes(t,-2,-1)@t
        power=gram[...,1,1]/(wroot**2).reshape(n,16,-1).sum(-1).clip(min=1.e-12)
        return np.stack([gram[...,0,1],gram[...,0,0],power],axis=-1)
    axis=centers[:,:,:,1]-centers[:,:,:,0]
    edges=np.angle(axis[:,:,0]/axis[:,:,1])
    rows=frames.reshape(n*2,19200)
    packet=np.broadcast_to(rows.reshape(n,1,2,-1),(n,9,2,19200)).reshape(-1,19200)
    line,pix=np.nonzero(packet)
    counts=np.bincount(line,minlength=len(packet)).reshape(-1,9,2)
    _,delta,_=audit.camera(counts,pix,packet[line,pix],hom)
    rates=(np.hstack([delta[:,0],edges])/lag[:,None]).clip(-2,2)
    return dict(raw=moments(y),local=moments(diff),shared=moments(clean),angle=rates)


def derive(frames,hom,lag,b,stats):
    n=len(frames)
    batches=[residuals(frames[j:j+8],hom[j:j+8],lag[j:j+8],stats) for j in range(0,n,8)]
    t={k:np.concatenate([row[k] for row in batches]) for k in batches[0]}
    normal=whole.derive(t,b)
    t['local']=t['shared']
    return normal,whole.derive(t,b)


def development(model,stats):
    with np.load(ROOT/'development.npz') as f:
        evidence=dict(f)
    assert tuple(evidence['entry'].shape)==(4,2,320,2,120,160)
    for j in range(8):
        with np.load(cal.earlier.old.ROOT/'dev'/f'prefix_{j:02d}.npz') as f:
            raw=dict(f)
        sl=slice(40*j,40*j+40)
        same(raw['seed'],evidence['seed'][sl])
        t=base.TIMES[None,:5,None]+raw['width'][:,:,None]*np.linspace(-.5,.5,9)
        r,phi,sign,_,u,_,x,y,dx,dy=raw['parameters'].T[:,:,None,None]
        angles=phi[:,None]+sign[:,None]*u[:,None]*np.stack([np.minimum(0.,t+.017),t],1)
        disk=r[:,None]*np.exp(1j*angles)
        mid=(x+1j*y+t*(dx+1j*dy)+(raw['jitter'][...,0]+1j*raw['jitter'][...,1])[...,None])[:,None]
        pos=np.stack([mid+disk,mid-disk],-1)
        hist=raw['gray'].swapaxes(0,1).reshape(40,2,5,2,19200)
        base.project(raw,pos,hist,False)
        stats['history']+=hist.size//19200
        slope=features(hist[:,1],raw,model,stats)['b']
        lag=raw['width'][:,4]*raw['polarity'][:,4]*3/8
        entry=evidence['entry'][:,:,sl]
        hom=raw['hom']
        for i,s in enumerate(raw['seed']):
            params=parameters(s)
            np.testing.assert_allclose(params,evidence['params'][40*j+i],rtol=0.,atol=1.e-14)
            for a,h in enumerate(hom[i]):
                p=params[a]
                def run(q):
                    return single(s,pos[i,:,4],h,a,raw['polarity'][i,4],q)
                expected=entry[:,:,i,a].reshape(4,2,19200)
                same(run(p),expected[:3])
                same(run([*p[:4],0.,0.])[0],expected[3])
                stats['exposures']+=8
        for arm,images in enumerate(entry):
            for t,img in enumerate(images):
                fixed,gain=balance(img,hom)
                same(gain,evidence['gain'][arm,t,sl])
                origin=whole.derive(whole.terms(img,raw,stats),slope)
                corrected,shared=derive(fixed,hom,lag,slope,stats)
                for k,inputs in enumerate((origin,corrected,shared)):
                    for name,v in inputs.items():
                        whole.close(evidence[name][3*arm+k,t,sl],v,stats,'spectral_'+name)
                    stats['histories_checked']+=len(slope)
        print('Verified development block',j+1,flush=True)


def main():
    if not __debug__:
        raise RuntimeError('Use Python with assertions')
    document=(ROOT/'calibration.json').read_bytes()
    assert sha256(document).hexdigest()==local.HASH
    meta=json.loads(document)
    for k,h in meta['sha256'].items():
        assert sha256((ROOT/k).read_bytes()).hexdigest()==h
    meter=base.MEASURE/'model.json'
    assert sha256(meter.read_bytes()).hexdigest()==meta['meter']['model.json']
    stats=Counter()
    development(json.loads(meter.read_bytes()),stats)
    assert (stats['history'],stats['exposures'],stats['histories_checked'])==(6400,5120,7680)
    print(dict(stats),flush=True)


if __name__=='__main__':
    main()
