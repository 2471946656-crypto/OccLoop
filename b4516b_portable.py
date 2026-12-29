"""Check preselected raw single cases against the complete trial and time the example."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from time import perf_counter_ns
from hashlib import sha256
from itertools import product
from collections import Counter
import numpy as np
import json

ROOT=Path(__file__).resolve().parent/'b45'/'duration'
DATA=ROOT/'trial'
BOUND='7797fcd3426b76685e14feba3bd6b9e6f18203bb90b822cae4b7ae57482b5694'
spec=spec_from_file_location('inspector',ROOT/'inspect_clock.py')
app=module_from_spec(spec)
spec.loader.exec_module(app)


def read(name):
    raw=(DATA/name).read_bytes()
    assert sha256(raw).hexdigest()==lock['sha256'][name]
    with np.load(DATA/name) as f:
        return dict(f)


def inspect(record,j,truth,sl,grid,checks):
    i=int(np.flatnonzero(record['keep'])[0])
    u=i+sl
    assert grid['keep'][u] and grid['seed'][u]==record['seed'][i]
    values=record['values'][i].copy()
    values[:,:,1]+=values[:,:,0]
    for a,b,c,w in product(range(2),range(2),range(3),range(2)):
        ids=grid['ids'][c]
        frames=np.zeros((9,2,120,160),'u1')
        for k,(x,y) in enumerate(record['origin'][i]):
            frames[:,k,y:y+40,x:x+40]=values[w,a,b,ids,k]
        idx=u,a,b,c,w
        for q in (0,1):
            result=app.inspect_frames(frames,record['hom'][i],np.full(9,.022),
                record['polarity'][i,ids],grid['grid'][ids],b,q)
            assert result['query_index']==truth['query'][idx]
            assert result['plan']==list(lock['plans'])[c]
            assert result['candidates']==[z for z in (0,1) if truth['masks'][idx][1]&(1<<z)]
            assert result['forced_diagnostic']==truth['answer'][idx][j,q]
            if truth['valid'][idx]:
                np.testing.assert_array_equal(truth['durations2'][idx][1],np.array(result['required_ms'])*2000)
                assert result['one_turn_diagnostic']==truth['answer'][idx][3,q]
            else:
                assert result['status']=='invalid' and result['required_ms'] is None
            checks['replies']+=1
        checks['episodes']+=1


def timed():
    with np.load(ROOT/'reserve6.npz') as f:
        packet=dict(f)
    ms=[]
    for i in range(125):
        stamp=perf_counter_ns()
        app.inspect_frames(**packet,reported_flip=0)
        dt=(perf_counter_ns()-stamp)*1.e-6
        if i>=5:
            ms.append(dt)
    return dict(calls=len(ms),median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Use assertions')
    blob=(DATA/'bound.json').read_bytes()
    assert sha256(blob).hexdigest()==BOUND
    lock=json.loads(blob)
    g=read('design.npz')
    j=lock['policies'].index('clock_dp')
    stats=Counter()
    for law in lock['laws']:
        reference=read(law+'_potential.npz')
        for shard in range(24):
            inspect(read(f'bank/{law}_{shard:02d}.npz'),j,reference,40*shard,g,stats)
        print(law,'checked',dict(stats),flush=True)
    assert (stats['episodes'],stats['replies'])==(3456,6912)
    report=dict(source=sha256((ROOT/'inspect_clock.py').read_bytes()).hexdigest(),bound=BOUND,
                episodes=stats['episodes'],replies=stats['replies'])
    p=ROOT/'portable.json'
    if not p.exists():
        p.write_bytes((json.dumps(dict(report,timing=timed()),indent=2)+'\n').encode())
    saved=json.loads(p.read_bytes())
    assert saved.pop('timing')['calls']==120 and report==saved
    print('Portable replay passed',report)
