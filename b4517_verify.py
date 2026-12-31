"""B45.17 full image, entry memory, physical path and conditional policy replay.

Use an independent per-pixel projection, QR residuals and path reconstruction.
Read-only. Each job can cover one of F, D, FT and DT or a subset of its 24 blocks.
No original renderer, scheduler, policy or scorer is imported.
"""
from collections import Counter
import argparse
import json
import numpy as np
import b4514_verify as audit
import b4515i_verify as base
from b4515k_verify import features,maps,banks
import b4515k_calcheck as cal
import b4515m_sensorcheck as sensor
import b4517_calcheck as local
import b4517_audit as engine
from b4517_cloud import inputs,ROOT,BOUND,sha

same=np.testing.assert_array_equal
LAWS=('F','D','FT','DT')
TYPES='GTXH'
STATES='CJ'


def source(raw,sl,grid):
    for key in ['seed','beta','lens','keep']:
        same(grid[key][sl],raw[key])
    for i,s in enumerate(raw['seed']):
        np.testing.assert_allclose(grid['radiometry'][sl][i],sensor.parameters(s),rtol=0.,atol=1.e-14)
        rng=np.random.default_rng([451633,int(s)])
        signs=rng.choice([-1.,1.],2)
        same(grid['slope'][sl][i],signs*rng.uniform(.0015,.0035,2))
        rng=np.random.default_rng([451711,int(s)])
        assert raw['beta'][i]==rng.choice([-1.,1.])*rng.uniform(.004,.008)
        assert raw['lens'][i]==np.random.default_rng([451712,int(s)]).integers(2)


def projection(raw,sl,grid,images,law,stats):
    degraded=law.endswith('T')
    pose=base.audit_positions(raw,law)
    same(pose[:,0,:5],pose[:,1,:5])
    poses=[raw['hom'],maps(raw)]
    for h,frame in zip(poses,images,strict=True):
        base.project({**raw,'hom':h},pose,frame,degraded)
        stats['mono_images']+=frame.size//19200
    for i,seed in enumerate(raw['seed']):
        for j in range(2):
            u=1j*grid['slope'][sl][i,j]
            config=grid['radiometry'][sl][i,j]
            for k,drift in enumerate((0j,u,-u)):
                for p in range(4):
                    y=engine.single(seed,pose[i,:1,p],poses[0][i,j],j,1.,config,degraded,drift,p)
                    same(y[2,0],raw['white'][i,k,p,j].ravel())
                    stats['past_images']+=1
                if k==2:
                    continue
                for m,field in enumerate(('color','shift_color')):
                    y=engine.single(seed,pose[i,:1,4],poses[m][i,j],j,raw['polarity'][i,4],
                                    config,degraded,drift)
                    same(y[:,0],raw[field][i,k,:,j].reshape(3,19200))
                    stats['entry_images']+=3


def history(raw,field):
    if field!='H':
        return raw['white'][:,TYPES.index(field)]
    out=raw['white'][:,1].copy()
    for i,j in enumerate(raw['lens']):
        out[i,:,j]=raw['white'][i,2,:,j]
    return out


def scores(arm,known,fixed,frame,meta,model,params,d,sl,stats):
    fit,old,cut,learned=params
    hom=meta['hom']
    lag=meta['width'][:,4]*meta['polarity'][:,4]*3/8
    s=engine.summary(frame,hom,lag,stats)
    rates=engine.speed(frame,hom,s['angle'],lag)
    trace={}
    obs=engine.compare(known,s,rates,trace)
    if arm=='L':
        same(d['calibration_sign'][sl],trace['calibration_sign'])
        stats['directions']+=trace['calibration_sign'].size
        result={tag:local.activate(obs[tag],learned[tag]) for tag in local.ARMS[:9]}
        z=result['memory']
        other=[result[tag][:,6] for tag in local.ARMS[:9] if tag!='memory']
        return np.column_stack([z[:,6],*other,z[:,:6],z[:,8:10]])
    if arm=='U':
        return local.activate(obs['paired'],learned['U'])[:,6]
    sequence=np.concatenate([fixed,frame[:,None]],axis=1)
    track=features(sequence.reshape(len(frame),5,2,19200),meta,model,stats)
    legacy=cal.calculate(track,fit,old,cut)['margins']
    ix=[cal.CLOCKS.index(k)-3 for k in ['fisher16','linear','mix','instant']]
    z=local.activate(obs['current'],learned['W'])
    return np.column_stack([z[:,10],z[:,6],legacy[:,ix]])


def compare_margins(margin,z,arm,stats):
    """Keep the 1e-7 optical check, collecting all deviations before the final assertion."""
    assert z.shape==margin.shape and np.isfinite(z).all() and np.isfinite(margin).all()
    same(margin>=0,z>=0)
    gap=abs(margin-z)/(1+abs(margin))
    stats[arm+'_margin_gap']=max(stats[arm+'_margin_gap'],float(gap.max()))
    stats[arm+'_outside']+=int((gap>=1.e-7).sum())
    if arm=='L':
        for i in range(gap.shape[1]):
            key='L_column_'+str(i)+'_gap'
            stats[key]=max(stats[key],float(gap[:,i].max()))


def block(raw,grid,images,law,sl,table,model,ties,params,stats,paths):
    source(raw,sl,grid)
    if params:
        projection(raw,sl,grid,images,law,stats)
    h=raw['hom']
    for field in TYPES:
        hist=history(raw,field)
        past=[sensor.balance(hist[:,i],h) for i in range(4)]
        fixed=np.stack([img for img,gain in past],axis=1)
        gains=np.stack([gain for img,gain in past],axis=1)
        if params:
            known=engine.historical([engine.summary(img,h,np.zeros(len(h)),stats) for img,gain in past])
        for j,state in enumerate(STATES):
            entry=raw['shift_color' if j else 'color'][:,int(field!='G')]
            for index,arm in enumerate('LWU' if params else 'LW'):
                d=table[field+state+('L' if arm=='U' else arm)]
                frame,gain=sensor.balance(entry[:,index],h)
                alpha='flat_gain' if arm=='U' else 'channel_gain'
                same(d[alpha][sl,:4],gains)
                same(d[alpha][sl,4],gain)
                if params:
                    z=scores(arm,known,fixed,frame,raw,model,params,d,sl,stats)
                    margin=d['flat_margin' if arm=='U' else 'margins'][sl]
                    compare_margins(margin,z,arm,stats)
                    if arm!='U':
                        same(d['choices'][sl,3:],1+(z>=0))
                    stats['margins']+=z.size
                if paths and arm!='U':
                    q=images[j].copy()
                    q[:,:,:4]=fixed.reshape(len(h),1,4,2,-1)
                    q[:,:,4]=frame.reshape(len(h),1,2,-1)
                    same((q[:,0]!=q[:,1]).sum((2,3)),d['different_pixels'][sl])
                    for k in range(3):
                        base.references(raw,q,d,k,sl.start,model,ties,stats)
                    del q


def table_for(law,optical,paths):
    table={}
    for key in [f+s+a for f in TYPES for s in STATES for a in 'WL']:
        names=['channel_gain']
        if optical:
            names+=['choices','margins']
            if key.endswith('L'):
                names+=['calibration_sign','flat_gain','flat_margin']
        if paths:
            names+=['reading','center','cuts','address','routes','signs','potential','available']
        with np.load(ROOT/(law+key+'_potential.npz')) as f:
            data={name:f[name] for name in names}
        if paths:
            with np.load(ROOT/(law+key+'_labels.npz')) as f:
                data.update(dict(f))
        table[key]=data
    return table


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('law',choices=LAWS)
    p.add_argument('--stage',choices=['optical','paths','both'],default='both')
    p.add_argument('--first',type=int,default=0,help='first block, zero-based')
    p.add_argument('--stop',type=int,default=24,help='exclusive end')
    a=p.parse_args()
    assert 0<=a.first<a.stop<=24
    paths=a.stage!='optical'
    optical=a.stage!='paths'
    bound=inputs()
    assert bound['legacy']==cal.CAL
    for k,v in bound['meter'].items():
        assert audit.file_hash(base.MEASURE/k)==v
    model,ties=[json.loads((base.MEASURE/(k+'.json')).read_bytes()) for k in ('model','ties')]
    info=dict(bound=BOUND,law=a.law,stage=a.stage,first=a.first,stop=a.stop)
    if paths:
        info['source']=sha(ROOT/'results.json')
        out=json.loads((ROOT/'results.json').read_bytes())
        assert out['bound']==BOUND and set(out['labels'])=={k+'_labels.npz' for k in bound['conditions']}
        for k,v in out['labels'].items():
            assert sha(ROOT/k)==v
    params=None
    if optical:
        fit,_=cal.check()
        old=cal.earlier.model()
        cut=cal.earlier.old.model()['thresholds']['aligned_fit']['cut']
        params=fit,old,cut,local.check()
    with np.load(ROOT/'design.npz') as f:
        grid=dict(f)
    same(grid['stamps'],base.TIMES)
    table=table_for(a.law,optical,paths)
    stats=Counter()
    for j in range(a.first,a.stop):
        with np.load(ROOT/'bank'/f'{a.law}_{j:02d}.npz') as f:
            raw=dict(f)
        block(raw,grid,banks(raw),a.law,slice(40*j,40*j+40),table,model,ties,params,stats,paths)
        n=j+1-a.first
        if optical:
            assert [stats[k] for k in ('mono_images','past_images','entry_images','directions','margins')]==[
                3520*n,960*n,960*n,15360*n,7680*n]
        if paths:
            assert [stats[k] for k in ('packets','paths','potential')]==[3840*n,92160*n,115200*n]
        print('B4517_BLOCK',a.law,j,a.stage,flush=True)
    print('B4517_REPLAY',json.dumps(dict(**info,counts=dict(stats)),sort_keys=True),flush=True)
    assert all(stats[arm+'_outside']==0 for arm in 'LWU'),'Check reported optical deviations'


if __name__=='__main__':
    main()
