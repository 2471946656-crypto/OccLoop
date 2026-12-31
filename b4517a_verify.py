"""B45.17a optical and path audit, independent of capture, decoding and scoring.

Use the frozen poses and raw sensor inputs. Rebuild every measurement and both
answers for every packet, including the 80 groups outside the release list.
Pass the saved continuous quantities to the next discrete stage only after
checking them. This separates numerical tolerance from exact branch identity.
"""
from contextlib import ExitStack
from unittest.mock import patch
from collections import Counter
import argparse
import json
import numpy as np
import b4513_reference as geom
import b4513_guard_audit as curves
import b4514_verify as audit
from b4514_sensor_check import POINTS,GRID
from b4515c_verify import reconstruct_policy
import b4515g_review as turns
from b4515i_verify import audit_positions
from b4515k_verify import maps
import b4515m_sensorcheck as sensor
import b4517_audit as engine
import b4517_calcheck as calibration
from b4517a_core import (ROOT,REFERENCE,REPO,SIZE,BLOCKS,LAWS,ORDER,AXIS,
                          load,path,bound,digest,same)

# Regenerate the actual, time ordered camera schedule independently of the producer.
SCHEDULES={1:[0,1,2,3,4,9,5,7,8],2:[0,1,2,3,4,5,7,10,8]}
TIMES=np.array([-1,-.75,-.50,-.25,0,.75,1,1.25,2,.375,1.625])


def load_models():
    def model(name):
        return json.loads((ROOT.parent/name).read_bytes())
    f=REFERENCE/'calibration.json'
    assert digest(f)==calibration.FROZEN and calibration.NAMES[6]=='logit48'
    return (model('arrow/model.json'),model('arrow/ties.json'),
            model('value/model.json'),model('gain/model.json'),
            json.loads(f.read_bytes())['fitted']['memory'])


def audit_design(cfg,grid):
    assert cfg['policies']==turns.METHODS
    same(AXIS,TIMES)
    for i,v in SCHEDULES.items():
        same(v,ORDER[i])
    same(grid['taps'],np.arange(-4,5))
    with np.load(ROOT.parent/'arrow'/'design.npz') as f:
        same(grid['hom'],f['hom'])
    assert len(cfg['history'])==27
    rows=0
    for name,info in cfg['history'].items():
        assert digest(REPO/name)==info['sha256']
        with np.load(REPO/name) as f:
            keys=[k for k in f if 'seed' in k.lower()]
            assert {k:f[k].size for k in keys}==info['fields']
            for k in keys:
                assert not np.isin(grid['seed'],f[k]).any()
                rows+=f[k].size
    return rows


def uncompress(raw):
    n=raw['counts']
    assert n.shape==(len(raw['seed']),2,2,2,6,2)
    splits=n.ravel().cumsum(dtype='i8')
    assert splits[-1]==len(raw['index'])==len(raw['pixels'])
    pos=raw['index'].astype('i8')
    assert (pos<19200).all() and (raw['pixels']!=0).all()
    flat=np.zeros((n.size,19200),'u1')
    start=0
    for x,stop in zip(flat,splits,strict=True):
        q=pos[start:stop]
        assert (np.diff(q)>0).all()
        x[q]=raw['pixels'][start:stop]
        start=stop
    return flat.reshape(*n.shape,19200)


def project_tail(raw,i,seed,rig,h,cam,poses,gray,degraded,stats):
    """Integer exposure levels, opposite temporal moments, one noise field."""
    inverse=np.linalg.inv(h)
    x,y,z=inverse@POINTS
    world=(x+1j*y)/z
    span=np.sqrt(np.abs(np.linalg.det(inverse)/z**3))*(1.65 if degraded else 1.22)
    for slot in range(5,11):
        xy=poses[:,slot]
        radius=.07+span.max()/2+.08*raw['width'][i,slot]+1.e-10
        use=abs(world-xy[:,4,:,None]).min((0,1))<=radius
        images=gray[i,rig,:,:,slot-5,cam]
        assert not images[:,:,~use].any()
        gap=abs(world[use]-xy[...,None]).min(2)
        fraction=np.clip(.5+(.07-gap)/span[use],0,1)
        if degraded:
            fraction=fraction**2*(3-2*fraction)
        level=np.rint(fraction*65535).astype('i8')
        polarity=int(raw['polarity'][i,slot])*(-1 if cam else 1)
        moment=(level*np.arange(-4,5)[None,:,None]).sum(1)*9*polarity
        intensity=40*level.sum(1)
        rng=np.random.default_rng([451406,int(seed),slot if slot<9 else 6,cam])
        gain=rng.uniform(120,218) if degraded else rng.uniform(145,202)
        u,v=GRID[:,use]
        variation=(.25 if degraded else .12)*np.cos(.42*u+.21*v+rng.uniform(0,2*np.pi))**5
        noise=rng.normal(0.,7.5 if degraded else 4.,19200)[use]
        for image,power in zip(images,(intensity+moment,intensity-moment),strict=True):
            relative=power/(360*65535.)
            sensed=np.where(power>0,np.rint(relative*gain*(1+variation)+noise),0.)
            same(sensed.clip(0,255).astype('u1'),image[:,use])
            stats['tail_images']+=2


def check_nuisance(raw,grid,i,seed,stats):
    # The V003 design contains two base cameras. The recorded nominal matrices
    # also include the per-group changes of pose and zoom, before any J shift.
    r=np.random.default_rng(int(seed)+1000000)
    r.random(3)  # Unused polygon geometry in the original V003 setup.
    cameras=[]
    for base,sign in zip(grid['hom'],(-1,1),strict=True):
        phase=np.exp(1j*sign*r.uniform(.12,.36))
        dx,dy=r.uniform(-.04,.04,2)
        zoom=r.uniform(.88,1.06)
        m=base@np.array([[phase.real,-phase.imag,dx],[phase.imag,phase.real,dy],[0.,0.,1.]])
        m[:2]=zoom*m[:2]+(1.-zoom)*np.array([[79.5],[59.5]])*m[2:3]
        cameras.append(m)
    gap(np.stack(cameras),raw['hom'][i],'max_camera_gap',1.e-11,stats)
    r=np.random.default_rng([451405,int(seed)])
    ix=[0,1,2,3,4,5,6,7,8,6,6]
    same(r.uniform(.020,.022,9)[ix],raw['width'][i])
    j=r.uniform(.003,.012,9)*np.exp(1j*r.uniform(-np.pi,np.pi,9))
    gap(np.stack((j.real,j.imag),1)[ix],raw['jitter'][i],'max_jitter_gap',1.e-14,stats)
    same(r.choice([-1,1],9)[ix],raw['polarity'][i])
    r=np.random.default_rng([451581,int(seed)])
    base=[r.uniform(.09,.093),r.uniform(-np.pi,np.pi),*r.choice([-1,1],2),
          r.uniform(.80,1.10),r.uniform(.65,1.05),*r.uniform(-.055,.055,2)]
    v=r.uniform(0,.002)*np.exp(1j*r.uniform(-np.pi,np.pi))
    gap(np.array([*base,v.real,v.imag]),raw['parameters'][i],'max_parameter_gap',1.e-14,stats)


def project(raw,grid,gray,law,stats):
    degraded=law.endswith('T')
    pos=audit_positions(raw,law)
    same(pos[:,0,:5],pos[:,1,:5])
    calibrations=(raw['hom'],maps(raw))
    for i,seed in enumerate(raw['seed']):
        check_nuisance(raw,grid,i,seed,stats)
        rng=np.random.default_rng([451711,int(seed)])
        assert raw['beta'][i]==rng.choice([-1.,1.])*rng.uniform(.004,.008)
        source=sensor.parameters(seed)
        np.testing.assert_allclose(grid['radiometry'][i],source,rtol=0.,atol=1.e-14)
        rng=np.random.default_rng([451633,int(seed)])
        slopes=rng.choice([-1.,1.],2)*rng.uniform(.0015,.0035,2)
        same(grid['slope'][i],slopes)
        for cam in [0,1]:
            slope=1j*slopes[cam]
            param=grid['radiometry'][i,cam]
            for j in range(4):
                y=engine.single(seed,pos[i,:1,j],calibrations[0][i,cam],cam,1.,
                                param,degraded,slope,j)
                same(y[2,0],raw['white'][i,j,cam].ravel())
                stats['white_images']+=1
            for rig,hs in enumerate(calibrations):
                h=hs[i,cam]
                y=engine.single(seed,pos[i,:1,4],h,cam,raw['polarity'][i,4],
                                param,degraded,slope,4)
                same(y[0,0],raw['entry'][i,rig,cam].ravel())
                stats['entry_images']+=1
                project_tail(raw,i,seed,rig,h,cam,pos[i],gray,degraded,stats)


def gap(a,b,key,tol,stats):
    assert a.shape==b.shape
    e=float(np.abs(a-b).max())
    assert e<tol,(key,e)
    stats[key]=max(stats[key],e)


def check_outputs(data,actual,rotation,frames,hom,width,polarity,times,models,stats):
    model,ties,pair,gate,_=models
    raw=frames.reshape(-1,19200)
    r,p=np.nonzero(raw)
    counts=np.bincount(r,minlength=len(raw)).reshape(-1,9,2)
    centers,delta,info=audit.camera(counts,p,raw[r,p],hom)
    measurements=audit.gauges(delta,info,width,polarity,model)
    gap(centers,data['center'],'max_center_gap',1.e-11,stats)
    gap(measurements,data['reading'],'max_reading_gap',1.e-10,stats)
    same(abs(measurements[:,5:,8]).argmax(1),data['address'])
    x=data['center']
    y,compatible,intended,error=audit.labels(x,actual,rotation)
    same(y,data['truth'])
    same(compatible,data['true_paths'])
    same(intended,data['intended'])
    same(abs(rotation).argmax(1)-4,data['fault'])
    gap(error,data['max_error'],'max_label_gap',1.e-13,stats)
    same((error>.02)|~intended.any(1),data['bad_input'])
    with ExitStack() as stack:
        for module in (geom,curves,audit):
            stack.enter_context(patch.object(module,'T',times))
        cuts,features,available=geom.rescreen(x)
        same(cuts,data['cuts'])
        same(available,data['available'])
        policy=reconstruct_policy(x,cuts,features,data['reading'],model,ties)
    for k,v in policy.items():
        same(v,data[k])
    choices=cuts%4==0
    same(choices[:,::2].any(1).astype(int)+2*choices[:,1::2].any(1),data['mask'])
    d={k:v[:,None,None] for k,v in data.items()}
    g=turns.prior.reimplement(d,pair,gate)
    stats['max_moment_gap']=max(g,stats['max_moment_gap'])
    with patch.object(turns,'TIME',times),patch.object(turns.fixed,'TIME',times):
        turns.review_arrays(d)
    stats['packets']+=len(x)
    stats['paths']+=cuts.size
    stats['conditional_answers']+=data['policies'].size


def block(raw,grid,out,labels,law,models,stats):
    for k in ('seed','keep','beta'):
        same(raw[k],grid[k])
    gray=uncompress(raw)
    project(raw,grid,gray,law,stats)
    h=raw['hom']
    n=len(h)
    past=[sensor.balance(raw['white'][:,i],h)[0] for i in range(4)]
    known=engine.historical([engine.summary(frame,h,np.zeros(n),stats) for frame in past])
    lag=.375*raw['polarity'][:,4]*raw['width'][:,4]
    for rig in (0,1):
        entry=sensor.balance(raw['entry'][:,rig],h)[0]
        terms=engine.summary(entry,h,lag,stats)
        speed=engine.speed(entry,h,terms['angle'],lag)
        evidence=engine.compare(known,terms,speed)
        margin=calibration.activate(evidence['memory'],models[-1])[:,6]
        recorded=out['margin'][:,rig]
        gap(margin/(1+abs(recorded)),recorded/(1+abs(recorded)),
            'max_normalized_margin_gap',1.e-7,stats)
        same(1+(margin>=0),out['clock'][:,rig])
        stats['clocks']+=n
        prefix=np.stack([*past,entry],axis=1).reshape(n,5,2,19200)
        for clock,slots in SCHEDULES.items():
            # Rebuild a packet without reading counterfactuals into the estimator.
            ix=np.array(slots)
            rows=np.flatnonzero(out['clock'][:,rig]==clock)
            chosen=gray[rows,rig]
            base=chosen[:,0][:,:,ix[5:]-5]
            altered=chosen[:,1][:,:,ix[5:]-5]
            for condition in range(5):
                observed=base.copy()
                if condition:
                    observed[:,:,condition-1]=altered[:,:,condition-1]
                change=(observed!=base).sum((2,3,4))
                twin=(observed[:,0]!=observed[:,1]).sum((1,2,3))
                same(change,labels['changed_pixels'][rows,rig,condition])
                same(np.repeat(twin[:,None],2,1),labels['different_pixels'][rows,rig,condition])
                addr=out['address'][rows,rig,condition]
                same(condition-1==addr,labels['status'][rows,rig,condition])
                for start in range(0,len(rows),12):
                    s=slice(start,start+12)
                    group=rows[s].repeat(2)
                    joint=np.concatenate((prefix[group],observed[s].reshape(-1,4,2,19200)),1)
                    def extract(k):
                        return raw[k][rows[s]][:,:,ix].reshape(len(group),9,*raw[k].shape[3:])
                    data={}
                    for bank in (out,labels):
                        for k,v in bank.items():
                            if k not in ('clock','margin'):
                                data[k]=v[rows[s],rig,condition].reshape(len(group),*v.shape[4:])
                    check_outputs(data,extract('actual'),extract('rotation'),joint,h[group],
                                  raw['width'][group][:,ix],raw['polarity'][group][:,ix],
                                  TIMES[ix],models,stats)
    stats['blocks']+=1


def main(law,lock,first,stop):
    assert 0<=first<stop<=BLOCKS
    key,cfg,grid=bound()
    assert key==lock
    past=audit_design(cfg,grid)
    models=load_models()
    values=load(ROOT/(law+'_labels.npz'))
    counters=Counter()
    for k in range(first,stop):
        s=slice(k*SIZE,(k+1)*SIZE)
        a=load(path(law,k))
        b=load(path(law,k,True))
        y={key:x[s] for key,x in values.items()}
        settings={key:v if key=='hom' else v[s] for key,v in grid.items()
                  if key in ('seed','keep','beta','hom','slope','radiometry')}
        block(a,settings,b,y,law,models,counters)
        print('B4517A_BLOCK',law,k,counters['packets'],flush=True)
    n=(stop-first)*SIZE
    for field,factor in dict(white_images=8,entry_images=4,tail_images=96,clocks=2,
                             packets=20,paths=480,conditional_answers=4440).items():
        assert counters[field]==n*factor,(field,counters)
    print('B4517A_REPLAY',json.dumps(dict(law=law,prior_rows=past,first=first,stop=stop,
          pixels=n*108*19200,**counters),sort_keys=True),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('law',choices=LAWS)
    cli.add_argument('--lock',required=True)
    cli.add_argument('--first',type=int,default=0)
    cli.add_argument('--stop',type=int,default=BLOCKS)
    args=cli.parse_args()
    main(args.law,args.lock,args.first,args.stop)
