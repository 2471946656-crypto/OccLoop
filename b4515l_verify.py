"""Alternate motion, projection, point localization, memory and path verification for B45.15l."""
from collections import Counter
import sys
import json
import numpy as np
import b4514_verify as audit
import b4515i_verify as base
from b4515j_verify import edge_estimates,starting
from b4515k_verify import maps,banks,features
import b4515l_calcheck as local
import b4515k_calcheck as cal

ROOT=local.ROOT
same=np.testing.assert_array_equal
BOUND='bf1b474e0b5c48aecce09414f185a7cc2a045d25bb8bddd3327532e2b38daab7'
STATES={'C':(0,0),'S':(1,1),'J':(0,1),'R':(1,0)}
LAWS=['F','D','FT','DT']


def frozen():
    bound=json.loads((ROOT/'bound.json').read_bytes())
    assert audit.file_hash(ROOT/'bound.json')==BOUND
    for root,files in [(ROOT,bound['sha256']),(base.MEASURE,bound['meter'])]:
        for key,want in files.items():
            assert audit.file_hash(root/key)==want
    return [json.loads((base.MEASURE/(name+'.json')).read_bytes()) for name in ['model','ties']]


def close(expected,recalculated,stats,key):
    gap=float(np.max(abs(expected-recalculated)/(1+abs(expected))))
    assert gap<1.e-7,(key,gap)
    stats[key+'_gap']=max(stats[key+'_gap'],gap)


def project_entry(raw,pos,mosaic,flat,transfer):
    """Evaluate all nine quadrature terms directly at each pixel. No parity stitching."""
    for i,seed in enumerate(raw['seed']):
        for j,h in enumerate(raw['hom'][i]):
            inv=np.linalg.inv(h)
            x,y,z=inv@base.POINTS
            plane=(x+1j*y)/z
            span=np.sqrt(abs(np.linalg.det(inv)/z**3))*(1.65 if transfer else 1.22)
            centers=pos[i,:,4]
            active=abs(plane-centers[:,4,:,None]).min((0,1))<.07+span.max()+.002
            r=abs(plane[active]-centers[...,None]).min(2)
            coverage=(.5+(.07-r)/span[active]).clip(0.,1.)
            if transfer:
                coverage=(3-2*coverage)*coverage*coverage
            value=np.rint(coverage*65535).astype('i8')
            u,v=base.GRID[:,active]
            sign=(1-2*((u+v).astype(int)&1))*(1-2*j)*raw['polarity'][i,4]
            dose=40+9*np.outer(np.arange(-4,5),sign)
            assert (dose.sum(0)==360).all() and dose.min()>=4
            rng=np.random.default_rng([451406,int(seed),4,j])
            gain=rng.uniform(120,218) if transfer else rng.uniform(145,202)
            lum=1+(.25 if transfer else .12)*np.cos(.42*u+.21*v+rng.uniform(0,2*np.pi))**5
            noise=rng.normal(0.,7.5 if transfer else 4.,19200)[active]
            for weights,img in [(dose,mosaic),(40,flat)]:
                signal=(weights*value).sum(1)/(360*65535.)
                out=np.where(signal>0,np.rint(signal*(gain*lum)+noise),0.)
                want=img[i,:,j].reshape(len(signal),19200)
                assert not want[:,~active].any()
                same(out.clip(0,255).astype('u1'),want[:,active])


def local_terms(frames,hom,lag,stats):
    """Fit shifted contours independently. Eliminate shifts with weighted QR on augmented rows."""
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
    a=m*wroot[...,None]
    reg=np.broadcast_to(1.e-4*np.eye(3),(*m.shape[:-2],3,3))
    q,_=np.linalg.qr(np.concatenate([a,reg],axis=-2),mode='reduced')
    q=q[...,:-3,:]
    diff=y-q@(np.swapaxes(q,-2,-1)@y)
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
    return dict(raw=moments(y),local=moments(diff),angle=rates)


def terms(gray,raw,stats):
    lag=raw['width'][:,4]*raw['polarity'][:,4]*3/8
    chunks=[local_terms(gray[i:i+8],raw['hom'][i:i+8],lag[i:i+8],stats) for i in range(0,len(gray),8)]
    return {k:np.concatenate([q[k] for q in chunks]) for k in chunks[0]}


def derive(t,b):
    g=1/np.where(b>=0,b.clip(min=.4),b.clip(max=-.4))
    def unpack(v):
        a,s,r=v.transpose(2,0,1)
        energy=s*b[:,None]**2
        return (a*b[:,None]/energy.clip(min=1.e-8)).clip(-3,4),energy/(r+.0004)
    x,p=unpack(t['local'])
    z,q=unpack(t['raw'])
    return dict(b=b,between=t['angle']*g[:,None],level=x,precision=p,raw=z,raw_precision=q)


def observe(t,b,values,stats):
    measurements=derive(t,b)
    for name,data in measurements.items():
        close(values[name],data,stats,'local_'+name)
    stats['prefixes']+=len(b)


def development(model,stats):
    with np.load(ROOT/'development.npz') as f:
        evidence=dict(f)
    for j in range(8):
        with np.load(cal.earlier.old.ROOT/'dev'/f'prefix_{j:02d}.npz') as f:
            raw=dict(f)
        same(raw['seed'],evidence['seed'][40*j:40*j+40])
        t=base.TIMES[None,:5,None]+raw['width'][:,:,None]*np.linspace(-.5,.5,9)
        r,phi,sign,_,u,_,x,y,dx,dy=raw['parameters'].T[:,:,None,None]
        angles=phi[:,None]+sign[:,None]*u[:,None]*np.stack([np.minimum(0.,t+.017),t],1)
        disk=r[:,None]*np.exp(1j*angles)
        mid=(x+1j*y+t*(dx+1j*dy)+(raw['jitter'][...,0]+1j*raw['jitter'][...,1])[...,None])[:,None]
        pos=np.stack([mid+disk,mid-disk],-1)
        gray=raw['gray'].swapaxes(0,1).reshape(40,2,5,2,19200)
        base.project(raw,pos,gray,False)
        stats['development']+=gray.size//19200
        slope=features(gray[:,1],raw,model,stats)['b']
        sl=slice(40*j,40*(j+1))
        all_entry=evidence['entry'][:,:,sl].transpose(0,2,1,3,4,5)
        same(all_entry[0].reshape(40,2,2,19200),gray[:,:,4])
        project_entry(raw,pos,all_entry[1],all_entry[2],False)
        stats['development']+=40*2*2*2
        for sensor in range(3):
            for i in range(2):
                t=terms(all_entry[sensor,:,i],raw,stats)
                observe(t,slope,{k:evidence[k][sensor,i,sl] for k in local.INPUTS},stats)


def optics(raw,images,law,records,index,model,stats):
    pos=base.audit_positions(raw,law)
    obs=[]
    derived=[]
    for shift,prefix in enumerate(['','shift_']):
        rig={**raw,'hom':maps(raw)} if shift else raw
        mosa=raw[prefix+'mosaic']
        flat=raw[prefix+'flat']
        base.project(rig,pos,images[shift],law.endswith('T'))
        project_entry(rig,pos,mosa[:,None].repeat(2,1),flat[:,None].repeat(2,1),law.endswith('T'))
        stats['evaluation']+=(images[shift].size+mosa.size+flat.size)//19200
        obs.append(features(images[shift][:,0,:5],raw,model,stats))
        derived.append([terms(y,raw,stats) for y in (images[shift][:,0,4],mosa,flat)])
    sl=slice(index,index+40)
    for s,(pre,post) in STATES.items():
        whole=records[s+'W']
        for k in ['lag','diff']:
            v=np.concatenate([obs[pre][k][:,:4],obs[post][k][:,4:]],axis=1)
            close(whole[k][sl],v,stats,k)
        close(whole['meter'][sl],obs[post]['meter'],stats,'meter')
        b=obs[pre]['b']
        close(whole['b'][sl],b,stats,'b')
        for j,(name,prefix) in enumerate([('W','local_'),('M','local_'),('M','uniform_')]):
            data=records[s+name]
            observe(derived[post][j],b,{k:data[prefix+k][sl] for k in local.INPUTS},stats)


def paths(raw,images,d,key,start,model,ties,stats):
    a,b=STATES[key[0]]
    current=np.concatenate([images[a][:,:,:4],images[b][:,:,4:]],axis=2)
    if key[1]=='M':
        x=raw['shift_mosaic' if b else 'mosaic']
        current[:,:,4]=x.reshape(40,1,2,-1)
    same((current[:,0]!=current[:,1]).sum((2,3)),d['different_pixels'][start:start+40])
    for j in range(3):
        base.references(raw,current,d,j,start,model,ties,stats)


def audit_part(pixels):
    model,ties=frozen()
    tag='optical' if pixels else 'replay'
    path=ROOT/(tag+'.json')
    report={'bound':BOUND}
    stats=Counter()
    if pixels:
        development(model,stats)
        print('Development projection checked',dict(stats),flush=True)
    else:
        optical=ROOT/'optical.json'
        assert json.loads(optical.read_bytes())['bound']==BOUND
        report['optical']=audit.file_hash(optical)
        results=ROOT/'results.json'
        record=json.loads(results.read_bytes())
        assert record['bound']==BOUND
        for k,v in record['labels'].items():
            assert audit.file_hash(ROOT/k)==v
        report['source']=audit.file_hash(results)
    with np.load(ROOT/'design.npz') as grid:
        same(grid['stamps'],base.TIMES)
        for k in LAWS:
            table={}
            for key in [s+a for s in STATES for a in 'WM']:
                with np.load(ROOT/(k+key+'_potential.npz')) as f:
                    if pixels:
                        keys=['local_'+x for x in local.INPUTS]
                        keys+=['b','meter','diff','lag'] if key[1]=='W' else ['uniform_'+x for x in local.INPUTS]
                    else:
                        keys=['reading','center','cuts','address','routes','signs','potential','available']
                    d={name:f[name] for name in keys}
                if not pixels:
                    with np.load(ROOT/(k+key+'_labels.npz')) as f:
                        d.update(dict(f))
                table[key]=d
            for j in range(22):
                with np.load(ROOT/'bank'/f'{k}_{j:02d}.npz') as f:
                    raw=dict(f)
                for name in ('seed','keep','beta'):
                    same(raw[name],grid[name][40*j:40*j+40])
                images=banks(raw)
                if pixels:
                    optics(raw,images,k,table,40*j,model,stats)
                else:
                    for key,d in table.items():
                        paths(raw,images,d,key,40*j,model,ties,stats)
                del images
            print(k,tag,dict(stats),flush=True)
            del table
    if pixels:
        assert (stats['development'],stats['evaluation'],stats['prefixes'])==(8960,337920,44160)
        assert stats['local_centers']==(640+7040)*3*8*2*2
        assert stats['edge_centers']==(320+7040)*5*8*2*2
        stats['gray']=(stats['development']+stats['evaluation'])*19200
    else:
        assert (stats['packets'],stats['paths'],stats['potential'])==(168960,4055040,5068800)
    report['counts']=dict(stats)
    if path.exists():
        old=json.loads(path.read_bytes())
        for k,x in stats.items():
            if k.endswith('_gap'):
                assert old['counts'][k]<1.e-7 and x<1.e-7
                old['counts'][k]=x
        assert old==report
    else:
        path.write_bytes((json.dumps(report,indent=2)+'\n').encode())


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['optics'],['paths']):
        raise RuntimeError('Use optics or paths with assertions enabled')
    if sys.argv[1:]!=['paths']:
        audit_part(True)
    if sys.argv[1:]!=['optics']:
        audit_part(False)
