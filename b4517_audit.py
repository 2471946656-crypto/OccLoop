"""Regenerate the stored development drawings and calculate their memory by a second projection."""
from collections import Counter
import numpy as np
import b4514_verify as audit
import b4515i_verify as base
from b4515j_verify import starting,edge_estimates
from b4515m_sensorcheck import X,Y,PLANE,parameters,balance
from b4515l_verify import close
import b4515k_calcheck as prev
import b4517_calcheck as frozen
same=np.testing.assert_array_equal
ROOT=frozen.ROOT


def single(seed,pos,h,cam,p,param,degraded=False,slope=0j,slot=4):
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
    rng=np.random.default_rng([451406,int(seed),slot,cam])
    lum=rng.uniform(120,218) if degraded else rng.uniform(145,202)
    stripes=np.cos(.42*X[mask]+.21*Y[mask]+rng.uniform(0,2*np.pi))**5
    lum=lum*(1+(.25 if degraded else .12)*stripes)
    light=lum*np.array([red,1,blue])[PLANE[cam,mask]]
    noise=rng.normal(0.,7.5 if degraded else 4.,19200)[mask]
    data=np.rint(dose*light+noise)
    out=np.zeros((*dose.shape[:2],19200),'u1')
    out[:,:,mask]=np.where(dose>0.,data,0).clip(0,255).astype('u1')
    return out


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
    coords=(u+1j*v-(79.5+59.5j))*.003
    coords=coords[:,None,None]*np.array([1,-1])[None,None,None,:,None,None]
    basis=extra[...,0]+1j*extra[...,1]
    c=basis.conj()*coords
    y=np.concatenate([y,np.stack([c.real,-c.imag],axis=-1)],axis=-1)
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
    rhs=a@diff.reshape(n,16,578,4)
    common=reduced@np.linalg.solve(lhs+1.e-8*np.eye(2),rhs)
    clean=diff-common.reshape(diff.shape)
    def products(z):
        q=z.reshape(n,16,-1,4)
        return np.swapaxes(q,-2,-1)@q
    axis=centers[:,:,:,1]-centers[:,:,:,0]
    count=(wroot**2).reshape(n,16,-1).sum(-1).clip(min=1.e-12)
    return dict(raw=products(y),data=products(clean),size=count,
                angle=np.angle(axis[:,:,0]/axis[:,:,1]),axis=initial[:,1]-initial[:,0])


def summary(frame,hom,lag,stats):
    data=[residuals(frame[j:j+8],hom[j:j+8],lag[j:j+8],stats) for j in range(0,len(frame),8)]
    return {k:np.concatenate([row[k] for row in data]) for k in data[0]}


def historical(known):
    arms=np.stack([t['axis'] for t in known],axis=1)
    angles=np.unwrap(np.angle(arms)*2,axis=1)*.5
    w=4*np.polyfit(np.arange(4),angles.T,1)[0]
    legacy=sum(v['data'] for v in known)
    state=legacy[:,:,[2,2,3,2,3],[2,3,3,1,1]]
    return w,legacy,known[-1]['data'],state


def compare(past,features,rates,diagnostic=None):
    w,old,last,_=past
    g=features['data'].copy()
    g[...,0,:]*=w[:,None,None]
    g[...,:,0]*=w[:,None,None]
    a=.75
    def variance(x):
        return .0004+x[...,1,1]/features['size']
    noise=variance(g)
    def dot(p,q):
        return (p*q).sum(-1)
    def inv(A,p):
        return (np.linalg.inv(A+1.e-8*np.eye(2))@p[...,None])[...,0]
    def solve(ref,direction,theta):
        # Evaluate minimized squared residual separately for each motion and agreement.
        s=g[...,1,2:]-theta*g[...,0,2:]+direction*ref[...,1,2:]
        part=g[...,2:,2:]+ref[...,2:,2:]
        cost=dot(s,inv(part,s))
        return g[...,1,1]+theta**2*g[...,0,0]-2*theta*g[...,0,1]-cost
    def cases(ref,sign):
        return np.stack([solve(ref,sign,z) for z in [0.,a,a/2]],axis=-1)
    def read(c):
        left,right,mid=np.moveaxis(c,2,0)
        h=2*(left+right-2*mid)/a**2
        return dict(level=((a*h+(left-right)/a)*.5/h.clip(min=1.e-8)).clip(-3.,4.),
                    precision=h.clip(min=0.)/noise)
    same_dir=cases(old,1.)
    opposite=cases(old,-1.)
    mixed=np.where((same_dir[...,2]<=opposite[...,2])[...,None],same_dir,opposite)
    tag=read(same_dir)
    result=dict(memory=tag,reversed=read(opposite),commit=read(mixed),last=read(cases(last,1.)),
                entry_fit=read(cases(np.zeros_like(last),1.)))
    def difference(rows):
        signal=(rows[...,0]-rows[...,1])/(2.*a)
        return dict(level=(a/2+signal/(tag['precision']*noise).clip(min=1.e-8)).clip(-3.,4.),
                    precision=tag['precision'])
    result['profile']=difference(np.minimum(same_dir,opposite))
    contrast=(same_dir-opposite)/noise[...,None]
    picked=contrast.reshape(len(g),8,2,3).sum(2).repeat(2,axis=1)
    if diagnostic is not None:
        per=contrast.reshape(len(g),8,2,3)
        joint=per.sum(2,keepdims=True)
        tests=np.concatenate([per,joint],2)[...,:2].transpose(0,3,1,2)
        diagnostic['calibration_sign']=np.where(tests>0.,-1,1).astype('i1')
    result['paired']=difference(np.where(picked<=0.,same_dir,opposite))
    current_h=g[...,0,0]
    current_u=g[...,1,0]
    field=inv(old[...,2:,2:],old[...,1,2:])
    channel=g[...,0,2:]
    infl=dot(channel,inv(old[...,2:,2:],channel))
    result['plug']=dict(level=((current_u-dot(field,channel))/current_h.clip(min=1.e-8)).clip(-3.,4.),
                   precision=current_h**2/(current_h+infl.clip(min=0.)).clip(min=1.e-8)/noise)
    result['current']=dict(level=(current_u/current_h.clip(min=1.e-8)).clip(-3.,4.),
                           precision=current_h/noise)
    raw=features['raw']
    power=raw[...,0,0]*w[:,None]**2
    raw_y=raw[...,0,1]*w[:,None]
    old_read=np.sign(w)/np.maximum(.4,abs(w))
    for d in result.values():
        d.update(b=w,raw=(raw_y/power.clip(min=1.e-8)).clip(-3.,4.),raw_precision=power/variance(raw),
                 between=rates*old_read[:,None])
    return result


def speed(frame,hom,angle,lag):
    data=frame.reshape(len(frame),1,2,-1)
    slots=np.repeat(data,9,axis=1).reshape(-1,19200)
    line,pix=np.nonzero(slots)
    counts=np.bincount(line,minlength=len(slots)).reshape(-1,9,2)
    _,d,_=audit.camera(counts,pix,slots[line,pix],hom)
    return (np.hstack([d[:,0],angle])/lag[:,None]).clip(-2.,2.)


def source(raw,white,entry,stats):
    times=base.TIMES[None,:5,None]+raw['width'][:,:,None]*np.linspace(-.5,.5,9)
    r,phi,sign,_,u,_,x,y,dx,dy=raw['parameters'].T[:,:,None,None]
    mid=x+1j*y+times*(dx+1j*dy)+(raw['jitter'][...,0]+1j*raw['jitter'][...,1])[...,None]
    angles=phi+sign*u*times
    start=r*np.exp(1j*angles)
    history=np.stack([mid+start,mid-start],-1)[:,:4]
    forward=np.stack([phi+np.zeros_like(angles),angles],1)
    m=mid[:,None]
    radii=r[:,None]*np.exp(1j*forward)
    current=np.stack([m+radii,m-radii],-1)[:,:,4]
    for i,seed in enumerate(raw['seed']):
        params=parameters(seed)
        rng=np.random.default_rng([451633,int(seed)])
        signed=rng.choice([-1.,1.],2)
        tangent=1j*signed*rng.uniform(.0015,.0035,2)
        for j,h in enumerate(raw['hom'][i]):
            for k,field in enumerate([0j,tangent[j],-tangent[j]]):
                for past in range(4):
                    expect=single(seed,history[i,past:past+1],h,j,1.,params[j],slope=field,slot=past)[2,0]
                    same(white[k,i,past,j].reshape(-1),expect)
                    stats['past_images']+=1
                if k<2:
                    expect=single(seed,current[i],h,j,raw['polarity'][i,4],params[j],slope=field)
                    same(entry[k,:,:,i,j].reshape(3,2,-1),expect)
                    stats['entry_images']+=6


def run():
    frozen.check()
    stats=Counter()
    with np.load(ROOT/'pilot.npz') as f:
        d=dict(f)
    for j in range(8):
        sl=slice(40*j,40*j+40)
        with np.load(prev.earlier.old.ROOT/'dev'/f'prefix_{j:02d}.npz') as f:
            raw=dict(f)
        same(d['seed'][sl],raw['seed'])
        with np.load(ROOT/'development'/f'history_{j:02d}.npz') as f:
            same(f['seed'],raw['seed'])
            white,entry=f['white'],f['entry']
        source(raw,white,entry,stats)
        hom=raw['hom']
        lag=raw['polarity'][:,4]*raw['width'][:,4]*.375
        for k in range(3):
            past=[]
            for h in range(4):
                fixed,gain=balance(white[k,:,h],hom)
                for b in range(2):
                    for a in range(3):
                        same(gain,d['gain'][k,b,a,sl,h])
                past.append(summary(fixed,hom,np.zeros_like(lag),stats))
            reference=historical(past)
            close(d['memory_state'][k,sl],reference[3],stats,'state')
            for b in range(2):
                for a in range(3):
                    fixed,gain=balance(entry[min(1,k),a,b],hom)
                    same(gain,d['gain'][k,b,a,sl,4])
                    terms=summary(fixed,hom,lag,stats)
                    rates=speed(fixed,hom,terms['angle'],lag)
                    evidence=compare(reference,terms,rates)
                    if a==0:
                        selected=[(i,name) for i,name in enumerate(frozen.ARMS[:9])]
                    else:
                        selected=[(9,'current')] if a==1 else [(10,'paired')]
                    for label,name in selected:
                        for key,array in evidence[name].items():
                            close(d[key][k,label,b,sl],array,stats,key)
                        stats['prefix_measurements']+=len(fixed)
        print('Bayer development block',j+1,flush=True)
    assert (stats['past_images'],stats['entry_images'],stats['prefix_measurements'])==(7680,7680,21120)
    print(stats,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
