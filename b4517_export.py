"""Build B45.17's five-pair planner and nine-pair guarded DP as one NumPy-only file."""
from hashlib import sha256
import json,sys
import numpy as np
from b4515l_export import BASE,HEAD as COMMON,API as PROTOCOL,fragment
from b4517_cloud import ROOT,BOUND

POLICIES=['memory_logit48','current_logit48','plug_logit48','memory_fisher48','paired_logit48']
HEAD=COMMON.replace('B45.15l','B45.17').replace('b4515l_export','b4517_export').replace(
    'a correctly coded checkerboard\nentry image',
    'four white-light Bayer pairs and an RGB time-coded Bayer\nentry pair')
HEAD+="""
_GRID_Y,_GRID_X=np.indices((120,160))
FILTER=np.stack([((_GRID_X+j)&1)+(_GRID_Y&1) for j in (0,1)])
SCALE=.003
AMPLITUDE=.75
RIDGE=1.e-8
"""
SCHEDULE='''def _normalize(gray,h):
    x=gray.copy()
    centers=_locate(gray[:,:5],h)['center']
    for i in range(5):
        x[:,i],_=adjust(gray[:,i],h,centers[:,i])
    return x


def _plan(gray,h,w,p,policy):
    x=_normalize(gray,h)
    c=_locate(x,h)['center']
    v=c[:,:4,1]-c[:,:4,0]
    steps=(np.diff(np.arctan2(v[...,1],v[...,0]),axis=1)+np.pi/2)%np.pi-np.pi/2
    speed=steps@np.array([1.2,1.6,1.2])
    state=None
    for i in range(4):
        frame=batch(x[:,i],h,c[:,i])
        state=update(state,frame)
    final=batch(x[:,4],h,c[:,4],speed,.375*w[:,4]*p[:,4])
    arm=policy.rsplit('_',1)[0]
    z=readings_at_entry(final,state,update(None,frame))[arm]
    values=expand(z['level'],z['precision'])
    weights,cut=MODELS[policy]
    score=np.einsum('ni,i->n',values,weights)-cut
    if not np.isfinite(score).all():
        raise ArithmeticError('Invalid optical measurement')
    return 1+(score>=0).astype('i1'),score


'''
API=PROTOCOL[:PROTOCOL.index('def _plan')]+SCHEDULE+PROTOCOL[PROTOCOL.index('def schedule'):]
API=API.replace('B45.15l','B45.17').replace("policy='logit48'","policy='memory_logit48'")
API=API.replace("policy not in (*MODELS,'weighted')","policy not in MODELS")
API=API.replace('obs=_locate(gray,h)','obs=_locate(_normalize(gray,h),h)')
API=API.replace('    args=parser.parse_args()',"""    parser.add_argument('--policy',choices=tuple(MODELS),default='memory_logit48')
    args=parser.parse_args()""")
API=API.replace('schedule(**prefix)','schedule(**prefix,policy=args.policy)')
API=API.replace('query(**data)','query(**data,policy=args.policy)')


def checked():
    raw=(ROOT/'bound.json').read_bytes()
    assert sha256(raw).hexdigest()==BOUND
    record=json.loads(raw)
    for name in ('calibration.json','design.npz','bank/D_00.npz','DTJL_potential.npz'):
        assert sha256((ROOT/name).read_bytes()).hexdigest()==record['sha256'][name]
    return record


def export():
    record=checked()
    raw=(ROOT.parent/'arrow'/'model.json').read_bytes()
    assert sha256(raw).hexdigest()==record['meter']['model.json']
    meter=dict(coefficient=json.loads(raw)['meter']['coefficient'])
    fit=json.loads((ROOT/'calibration.json').read_bytes())['fitted']
    models={}
    for key in POLICIES:
        arm,name=key.rsplit('_',1)
        m=fit[arm][name]
        models[key]=[m['weights'],m['cut']]
    lens=(BASE/'b4512_lens.py').read_text(encoding='utf8')
    constants=lens[lens.index('CUTS ='):lens.index('def norm')].rstrip()
    parts=[HEAD.rstrip(),constants,'MODELS='+json.dumps(models,indent=2),
           'METER='+json.dumps(meter,indent=2),
           fragment('b4514_evidence.py',['measure','basis','readings']),
           fragment('b4515j_edge.py',['patches','illumination','refine','rate']),
           fragment('b4515l_edge.py',['code','combine']),
           fragment('b4515m_edge.py',['registration_term']),
           fragment('b4517_memory.py',['absolute','adjust','projected','extract','batch','update','prior',
                                       'solve','inner','readings_at_entry']),
           fragment('b4515l_policy.py',['expand']),
           fragment('b4512_lens.py',['norm','cross','features','enclosure','separation','track_cuts','classify']),
           fragment('b4513_motion.py',['length','dot','prefix_order','link_radius','radial_checks','rotation']),
           fragment('b4515f_policy.py',['coordinates']),
           fragment('b4515g_policy.py',['signs','reachable']),
           'TURN_PATTERNS=np.vstack([signs(7,0),signs(7,1)])',API]
    src='\n\n\n'.join(parts)+'\n'
    compile(src,'recover.py','exec')
    return src.encode()


def example():
    with np.load(ROOT/'design.npz') as f:
        i=int(np.flatnonzero(f['keep'])[0])
        stamps=f['stamps']
        select=f['select']
    with np.load(ROOT/'DTJL_potential.npz') as f:
        col=checked()['clocks']['L'].index('memory_logit48')
        take=select[f['choices'][i,col]]
    with np.load(ROOT/'bank/D_00.npz') as f:
        gray=np.zeros((9,2,19200),'u1')
        for j,t in enumerate(take):
            if j<4:
                gray[j]=f['white'][i,1,j].reshape(2,-1)
                continue
            if j==4:
                gray[j]=f['shift_color'][i,1,0].reshape(2,-1)
                continue
            pre='shift_'
            counts=f[pre+'counts']
            a=int(counts[:i].sum()+counts[i,0,:t].sum())
            for camera in [0,1]:
                b=a+int(counts[i,0,t,camera])
                gray[j,camera,f[pre+'index'][a:b]]=f[pre+'pixels'][a:b]
                a=b
        return dict(gray=gray.reshape(9,2,120,160),hom=f['hom'][i],
                    width=f['width'][i,take],polarity=f['polarity'][i,take],times=stamps[take])


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Run without flags to check. Use --write only in a clean copy.')
    script=ROOT/'recover.py'
    packet=ROOT/'example.npz'
    program=export()
    data=example()
    if sys.argv[1:]:
        if script.exists() or packet.exists():
            raise FileExistsError('Existing export')
        script.write_bytes(program)
        np.savez_compressed(packet,**data)
    assert script.read_bytes().replace(b'\r\n',b'\n')==program
    with np.load(packet) as f:
        assert set(f)==set(data)
        for k,v in data.items():
            np.testing.assert_array_equal(v,f[k])
    print('Portable inference file verified',len(program),'bytes',data['times'])


if __name__=='__main__':
    main()
