"""Second implementation of sensor-side observations and all downstream physical decisions."""
from collections import Counter
from pathlib import Path
import json,sys
import numpy as np
import b4514_verify as audit
import b4515i_verify as base
from b4515k_verify import features,maps,banks
import b4515k_calcheck as cal
import b4515l_verify as whole
import b4515m_sensorcheck as sensor
import b4515m_calcheck as local

ROOT=local.ROOT
same=np.testing.assert_array_equal
BOUND='b67e5accba01a35ff0d1284bd0497093b0669ccfce09de1b6d58abb4b0e51e6a'
LAWS=['F','D','FT','DT']
STATES='CJ'
FIELDS='GRT'
DP='one_guard_dp'


def frozen():
    bound=json.loads((ROOT/'bound.json').read_bytes())
    assert audit.file_hash(ROOT/'bound.json')==BOUND
    for root,files in [(ROOT,bound['sha256']),(base.MEASURE,bound['meter'])]:
        for key,want in files.items():
            assert audit.file_hash(root/key)==want
    return [json.loads((base.MEASURE/(name+'.json')).read_bytes()) for name in ['model','ties']]


def check_source(raw,sl,grid):
    for tag in ['seed','beta','keep']:
        same(grid[tag][sl],raw[tag])
    for i,s in enumerate(raw['seed']):
        np.testing.assert_allclose(grid['radiometry'][sl][i],sensor.parameters(s),rtol=0,atol=1.e-14)
        a=np.random.default_rng([451633,int(s)])
        signs=a.choice([-1.,1.],size=2)
        same(grid['slope'][sl][i],a.uniform(.0015,.0035,2)*signs)
        b=np.random.default_rng([451632,int(s)])
        assert raw['beta'][i]==b.choice([-1.,1.])*b.uniform(.004,.008)


def spectral_projection(raw,sl,grid,pose,h,observed,law,stats):
    # Two opposite worlds agree up to the end of the entry exposure.
    same(pose[:,0,4],pose[:,1,4])
    for i,seed in enumerate(raw['seed']):
        for j,view in enumerate(h[i]):
            slope=grid['slope'][sl][i,j]
            settings=grid['radiometry'][sl][i,j]
            for k,d in enumerate([0j,slope,slope*1j]):
                y=sensor.single(seed,pose[i,:1,4],view,j,raw['polarity'][i,4],
                                settings,law.endswith('T'),d)
                same(y[:,0],observed[i,k,:,j].reshape(3,19200))
                stats['color']+=3


def choice(sensor_code,frames,hist,meta,model,state,params,stats):
    """Rebuild score vectors directly from one sensor, never using simulated field parameters."""
    fit,old,cut,learned=params
    h=meta['hom']
    lag=meta['width'][:,4]*meta['polarity'][:,4]*3/8
    balanced,gain=sensor.balance(frames,h)
    def score(inputs,name):
        return local.activate(inputs,learned[sensor_code+'_'+name])
    if sensor_code=='W':
        prefix=hist[:,0,:5].copy()
        prefix[:,4]=balanced.reshape(len(frames),2,19200)
        all_frames=features(prefix,meta,model,stats)
        first=cal.calculate(all_frames,fit,old,cut)
        ix=[cal.CLOCKS.index(k)-3 for k in ['fisher16','linear','mix','instant']]
        slope=all_frames['b']
        h0=whole.derive(whole.terms(frames,meta,stats),slope)
        v=np.clip(all_frames['diff'][:,4]/lag[:,None],-2.,2.)
        divisor=np.sign(slope)*np.maximum(abs(slope),.4)
        h1={**h0,'between':v/divisor[:,None]}
        choice=np.column_stack([score(h0,'raw')[:,-1],score(h1,'balance')[:,-1],
                                first['margins'][:,ix]])
        state['slope']=slope
    else:
        slope=state['slope']
        fixed,projected=sensor.derive(balanced,h,lag,slope,stats)
        result=score(projected,'shared')
        if sensor_code=='U':
            choice=result[:,6]
        else:
            raw=whole.derive(whole.terms(frames,meta,stats),slope)
            choice=np.column_stack([result[:,6],score(raw,'raw')[:,6],score(fixed,'balance')[:,6],
                                    result[:,:6],result[:,8:10]])
    stats['schedules']+=len(frames)
    return gain,choice


def optics(raw,images,records,grid,sl,law,model,params,stats):
    pose=base.audit_positions(raw,law)
    for j,view in enumerate(STATES):
        h=raw['hom'] if j==0 else maps(raw)
        color=raw['color' if j==0 else 'shift_color']
        base.project({**raw,'hom':h},pose,images[j],law.endswith('T'))
        stats['conventional']+=images[j].size//19200
        spectral_projection(raw,sl,grid,pose,h,color,law,stats)
        for i,field in enumerate(FIELDS):
            state={}
            for a,index in [('W',1),('L',0),('U',2)]:
                y=color[:,i,index]
                est,score=choice(a,y,images[0],raw,model,state,params,stats)
                f=records[field+view+('L' if a=='U' else a)]
                name,tag=('flat_gain','flat_margin') if a=='U' else ('channel_gain','margins')
                same(f[name][sl],est)
                whole.close(f[tag][sl],score,stats,a+'_margin')
                actual=(score>=0)
                if a=='U':
                    same(f[tag][sl]>=0,actual)
                else:
                    same(f['choices'][sl,3:],1+actual)
                    same(f['choices'][sl,:3],np.tile([0,1,2],(len(y),1)))


def paths(raw,images,d,key,sl,model,ties,stats):
    field,state,arm=key
    prefix='' if state=='C' else 'shift_'
    color=raw[prefix+'color'][:,FIELDS.index(field),'LW'.index(arm)]
    balanced,gain=sensor.balance(color,raw['hom'])
    same(gain,d['channel_gain'][sl])
    current=np.concatenate([images[0][:,:,:4],images[STATES.index(state)][:,:,4:]],axis=2)
    current[:,:,4]=balanced.reshape(len(color),1,2,19200)
    same((current[:,0]!=current[:,1]).sum((2,3)),d['different_pixels'][sl])
    for j in range(3):
        base.references(raw,current,d,j,sl.start,model,ties,stats)

def part(law,pixels,model,ties,params,grid):
    tag='optical' if pixels else 'replay'
    report={'bound':BOUND,'law':law,'phase':tag}
    keys=['reading','center','cuts','address','routes','signs','potential','available','channel_gain']
    if not pixels:
        proof=ROOT/f'{law}_optical.json'
        assert json.loads(proof.read_bytes())['bound']==BOUND
        report['optical']=audit.file_hash(proof)
        report['source']=audit.file_hash(ROOT/'results.json')
    table={}
    for key in [f+s+a for f in FIELDS for s in STATES for a in 'WL']:
        names=keys
        if pixels:
            names=['channel_gain','choices','margins']
            if key.endswith('L'):
                names+=['flat_margin','flat_gain']
        with np.load(ROOT/(law+key+'_potential.npz')) as r:
            data={k:r[k] for k in names}
        if not pixels:
            with np.load(ROOT/(law+key+'_labels.npz')) as r:
                data.update(dict(r))
        table[key]=data
    stats=Counter()
    for j in range(24):
        sl=slice(40*j,40*j+40)
        with np.load(ROOT/'bank'/f'{law}_{j:02d}.npz') as f:
            raw=dict(f)
        check_source(raw,sl,grid)
        images=banks(raw)
        if pixels:
            optics(raw,images,table,grid,sl,law,model,params,stats)
        else:
            for key,d in table.items():
                paths(raw,images,d,key,sl,model,ties,stats)
        del images
        if (j+1)%6==0:
            print(law,tag,j+1,'blocks checked',flush=True)
    if pixels:
        assert (stats['conventional'],stats['color'],stats['schedules'])==(84480,34560,17280)
        stats['gray']=(stats['conventional']+stats['color'])*19200
    else:
        assert (stats['packets'],stats['paths'],stats['potential'])==(69120,1658880,2073600)
    report['counts']=dict(stats)
    print(report,flush=True)
    target=ROOT/f'{law}_{tag}.json'
    if target.exists():
        old=json.loads(target.read_bytes())
        for key,x in stats.items():
            if key.endswith('_gap'):
                assert old['counts'][key]<1.e-7 and x<1.e-7
                old['counts'][key]=x
        assert old==report
    else:
        target.write_bytes((json.dumps(report,indent=2)+'\n').encode())


def main():
    args=sys.argv[1:]
    if not __debug__ or not args or args[0] not in ('optics','paths') or len(args)>2:
        raise RuntimeError('Use optics or paths with optional law F, D, FT, DT')
    laws=LAWS if len(args)==1 else [args[1]]
    assert all(k in LAWS for k in laws)
    model,ties=frozen()
    with np.load(ROOT/'design.npz') as f:
        grid=dict(f)
    same(grid['stamps'],base.TIMES)
    pixels=args[0]=='optics'
    if pixels:
        fit,_=cal.check()
        old=cal.earlier.model()
        cut=cal.earlier.old.model()['thresholds']['aligned_fit']['cut']
        params=fit,old,cut,local.verify()
    else:
        report=json.loads((ROOT/'results.json').read_bytes())
        assert report['bound']==BOUND
        for key,v in report['labels'].items():
            assert audit.file_hash(ROOT/key)==v
        params=None
    for law in laws:
        part(law,pixels,model,ties,params,grid)


if __name__=='__main__':
    main()
