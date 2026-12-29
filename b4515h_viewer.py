"""Export actual integrated 8-bit camera samples and score slices to an offline report."""
from pathlib import Path
import json
import numpy as np
from hashlib import sha256
from base64 import b64encode
import sys

ROOT=Path(__file__).resolve().parent/'b45'/'sampling'
SCORE='bb2af8b0f3432000ced755d709574a2ee84117151fa89cb395ddd41adb1ea6cd'
SHOW=['pair','local','guard_dp','dp32','one_pair','one_guard_dp','one_blind']


def export():
    r=(ROOT/'results.json').read_bytes()
    assert sha256(r).hexdigest()==SCORE
    report=json.loads(r)
    idx=[report['methods'].index(name) for name in SHOW]
    controllers=report['controllers']
    with np.load(ROOT/'design.npz') as g:
        i=int(np.flatnonzero(g['keep'])[0])
        info=dict(seed=int(g['seed'][i]),times=g['stamps'].tolist(),orders=g['select'].tolist())
    detail={}
    for law in 'EDZ':
        with np.load(ROOT/'bank'/f'{law}_00.npz') as b:
            assert int(b['seed'][i])==info['seed']
            counts=b['counts']
            start=int(counts[:i].sum())
            offsets=np.r_[start,start+np.cumsum(counts[i].ravel(),dtype=int)]
            pixels=[]
            for a,z in zip(offsets,offsets[1:]):
                x=np.empty((z-a,3),dtype='u1')
                x[:,0]=b['index'][a:z]//256
                x[:,1]=b['index'][a:z]%256
                x[:,2]=b['pixels'][a:z]
                pixels.append(b64encode(x.tobytes()).decode('ascii'))
            assert len(pixels)==44
        with np.load(ROOT/(law+'_potential.npz')) as d,np.load(ROOT/(law+'_labels.npz')) as y:
            choice=d['choices'][i,0].tolist()+[1 if law=='E' else 2]
            truth=y['truth'][i,0].tolist()
            sample=dict(gray=pixels,choice=choice,true=truth,delta=y['different_pixels'][i].tolist(),
                        predicted=d['policies'][i][:,:,idx,0].tolist(),rate=float(d['speeds'][i,0,0]))
            detail[law]=sample
    charts={}
    for name,stat in report['scores']['release'].items():
        charts[name]=dict(n=stat['packets'],errors=np.array(stat['errors'])[:,idx].tolist())
    return dict(**info,items=detail,charts=charts,controllers=controllers,methods=SHOW)


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Enable assertions. --write rebuilds the page in a reproduction copy.')
    src=(ROOT/'viewer.tmpl').read_text(encoding='utf-8')
    assert src.count('__CONTENT__')==1
    data=export()
    raw=json.dumps(data,separators=(',',':'),allow_nan=False)
    expected=src.replace('__CONTENT__',raw).encode('utf-8')
    path=ROOT/'viewer.html'
    if sys.argv[1:]:
        path.write_bytes(expected)
    assert path.read_bytes()==expected
    print('First released group',data['seed'],'132 gray images and 5 score cohorts verified')


if __name__=='__main__':
    main()
