"""B45.17a fixed inputs and paths. NumPy only, no identity generation here."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parent
ROOT=REPO/'b45'/'execution'
REFERENCE=ROOT.parent/'reference'
PLAN='3b7923c02f0a8e89fa32cb4d9e10a9cbbbb18833f85537224de4241c44bc6b2a'
RECOVER='c3a1f1980325343992527f0f4bc3b79ebdc2e26f0208c271487675c98c741eb0'
AXIS=np.array([-8,-6,-4,-2,0,6,8,10,16,3,13])/8
ORDER=np.array([range(9),[0,1,2,3,4,9,5,7,8],[0,1,2,3,4,5,7,10,8]])
N,SIZE=800,40
BLOCKS=N//SIZE
LAWS=('F','D','FT','DT')
PAIRS={'FD':('F','D'),'FTDT':('FT','DT')}
RIGS='CJ'
MODES=('normal','single')
CODES={'G':'one_guard_dp','P':'one_pair','L':'one_local','B':'one_blind'}
COMPARE=(('G','G0'),('P','P0'),('L','L0'),('P','G'),('P','B'),('P','L'))
FILES=('plan.md','design.npz','setup.json')
same=np.testing.assert_array_equal


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(path,info):
    b=(json.dumps(info,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n').encode()
    if not path.exists():
        with path.open('xb') as f:
            f.write(b)
    assert path.read_bytes()==b,path


def save(path,**fields):
    for k,v in fields.items():
        x=np.asarray(v)
        if x.dtype.kind not in 'biuf' or not np.isfinite(x).all():
            raise ValueError('Non-numeric or nonfinite '+k)
    temp=path.with_suffix('.pending')
    if temp.exists() or path.exists():
        raise FileExistsError(path)
    with temp.open('xb') as f:
        np.savez_compressed(f,**fields)
    with np.load(temp,allow_pickle=False) as f:
        assert set(f)==set(fields)
        for k,v in fields.items():
            same(v,f[k])
    if path.exists():
        raise FileExistsError(path)
    temp.rename(path)


def load(path):
    with np.load(path,allow_pickle=False) as rows:
        return dict(rows)


def path(law,k,output=False):
    assert law in LAWS and 0<=k<BLOCKS
    tag='_output' if output else ''
    return ROOT/'bank'/f'{law}_{k:02d}{tag}.npz'


def design_ids():
    def perm(k):
        return np.stack([np.random.default_rng([451721,k,j]).permutation(20) for j in range(40)])
    seed=(1471710000+100*np.arange(40)[:,None]+perm(1)).ravel()
    keep=(perm(2)<18).ravel()
    assert len(np.unique(seed))==N and keep.sum()==720 and (keep.reshape(40,20).sum(1)==18).all()
    return seed,keep


def api():
    source=REFERENCE/'recover.py'
    assert digest(source)==RECOVER
    spec=importlib.util.spec_from_file_location('frozen',source)
    frozen=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    same(frozen.AXIS,AXIS)
    same(frozen.NEXT,ORDER)
    return frozen


def setup():
    assert digest(ROOT/'plan.md')==PLAN
    config=json.loads((ROOT/'setup.json').read_bytes())
    assert config['plan']==PLAN and config['recover']==RECOVER
    assert config['grid']==digest(ROOT/'design.npz')
    assert config['codes']==CODES and config['shards']==BLOCKS
    for name,h in config['prerequisites'].items():
        assert digest(REPO/name)==h,name
    grid=load(ROOT/'design.npz')
    seed,keep=design_ids()
    same(grid['seed'],seed)
    same(grid['keep'],keep)
    same(grid['select'],ORDER)
    same(grid['times'],AXIS)
    return config,grid


def bound():
    body=ROOT/'bound.json'
    spec=json.loads(body.read_bytes())
    names=[ROOT/name for name in FILES]+[path(law,k,t) for law in LAWS
                  for k in range(BLOCKS) for t in [False,True]]
    expected={file.relative_to(ROOT).as_posix():digest(file) for file in names}
    assert len(expected)==163 and spec['files']==expected
    assert spec['raw_count']==80 and spec['out_count']==80
    cfg,grid=setup()
    assert spec['codes']==CODES and spec['rows_per_law']==N
    return digest(body),cfg,grid
