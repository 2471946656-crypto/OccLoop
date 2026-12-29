"""Build a NumPy-only inference file using only the needed optical and path routines."""
import ast
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE/'b45'/'spectrum'
BOUND='b67e5accba01a35ff0d1284bd0497093b0669ccfce09de1b6d58abb4b0e51e6a'
# Reuse the validated time, path and query contracts as source text. No data from the previous run.
base=(BASE/'b4515l_export.py').read_text('utf-8')
parts={row.targets[0].id:ast.literal_eval(row.value) for row in ast.parse(base).body
       if isinstance(row,ast.Assign) and isinstance(row.targets[0],ast.Name) and row.targets[0].id in ['HEAD','API']}
HEAD=parts['HEAD'].replace('B45.15l','B45.15m').replace('b4515l_export','b4515m_export').replace(
    'a correctly coded checkerboard','an RGB time-coded Bayer')
HEAD+='\n_GRID_Y,_GRID_X=np.indices((120,160))\nFILTER=np.stack([((_GRID_X+j)&1)+(_GRID_Y&1) for j in (0,1)])\n'
API=parts['API'].replace('B45.15l','B45.15m')
for name in ('_plan','_decode'):
    a=API.index('\n',API.index('def '+name+'('))
    API=API[:a]+'\n    gray=_normalize(gray,h)'+API[a:]


def normalization():
    src=fragment('b4515m_edge.py',['correct'])
    rest=src[src.index('    measured,'):]
    function=('def _normalize(gray,hom):\n    x=gray.copy()\n'
              "    c=_locate(gray[:,:5],hom)['center'][:,4]\n")
    return function+rest.replace('return x,gain','return x')


def fragment(file,names):
    src=(BASE/file).read_text(encoding='utf8')
    result={node.name:ast.get_source_segment(src,node) for node in ast.parse(src).body
            if isinstance(node,ast.FunctionDef) and node.name in names}
    assert set(names)==set(result)
    return '\n\n\n'.join(result[k] for k in names)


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
    policy=json.loads((ROOT/'calibration.json').read_bytes())['models']['L_shared']
    models={key:[policy[key]['weights'],policy[key]['cut']] for key in ['logit48','fisher48','fisher16']}
    lens=(BASE/'b4512_lens.py').read_text(encoding='utf8')
    constants=lens[lens.index('CUTS ='):lens.index('def norm')].rstrip()
    parts=[HEAD.rstrip(),constants,'MODELS='+json.dumps(models,indent=2),
           'METER='+json.dumps(meter,indent=2),
           fragment('b4514_evidence.py',['measure','basis','readings']),
           fragment('b4515j_edge.py',['patches','illumination','refine','rate']),
           fragment('b4515l_edge.py',['code','combine']),
           fragment('b4515m_edge.py',['registration_term','orthogonal','project','patch_values']),
           normalization(),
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
        col=checked()['clocks']['L'].index('shared_logit48')
        take=select[f['choices'][i,col]]
    with np.load(ROOT/'bank/D_00.npz') as f:
        gray=np.zeros((9,2,19200),'u1')
        for j,t in enumerate(take):
            if j==4:
                gray[j]=f['shift_color'][i,2,0].reshape(2,-1)
                continue
            pre='' if j<4 else 'shift_'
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
    assert script.read_bytes()==program
    with np.load(packet) as f:
        assert set(f)==set(data)
        for k,v in data.items():
            np.testing.assert_array_equal(v,f[k])
    print('Portable inference file verified',len(program),'bytes',data['times'])


if __name__=='__main__':
    main()
