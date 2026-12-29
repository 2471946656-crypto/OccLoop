"""Localize predeclared assumption failures. Descriptive audit only, never recalibrate."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
import csv,io,json

ROOT=Path(__file__).resolve().parent/'b45'/'bursts'
DATA=ROOT/'trial'
SIGNATURE='f843b4bb28bf428ef12dba2ed1f90796b648fe4287e6fddeec3f1ad7a3d86a4a'


def read(name,digest):
    data=(DATA/name).read_bytes()
    assert sha256(data).hexdigest()==digest
    if name.endswith('json'):
        return json.loads(data)
    with np.load(io.BytesIO(data)) as f:
        return dict(f)


def write(dest,data):
    path=ROOT/dest
    if not path.exists():
        path.write_bytes(data)
    assert data==path.read_bytes()


def wrap(x):
    return (x+np.pi/2)%np.pi-np.pi/2


def summarize(rows):
    out={}
    for category in ('all','released','released_spread6'):
        x=[r for r in rows if (category=='all' or r[1]) and
           (not category.endswith('spread6') or r[5]=='spread6')]
        by_tick={(r[0],r[2],r[3],r[4],r[6],r[7]):r for r in x}
        unique=list(by_tick.values())
        groups=sorted(set(r[0] for r in x))
        prefix=[r for r in unique if r[7]<0]
        sides=[r for r in unique if r[7] in [0,400]]
        middle=[r for r in unique if 0<r[7]<400]
        record=Counter()
        for t in unique:
            record[t[7]]+=1
        out[category]=dict(rows=len(x),groups=len(groups),seeds=groups,
          packets=len(set(tuple(t[:7]) for t in x)),distinct_meter_inputs=len(by_tick),
          plan_without_prefix=len(set(tuple(t[:7]) for t in x if t[7]>=0)),
          unique_without_prefix_groups=len(set(t[0] for t in x if t[7]>=0)),
          prehistory=len(prefix),anchor=len(sides),internal=len(middle),
          law_optic=sorted(set(t[2]+'_'+t[3] for t in x)),
          peak=max([abs(t[9]) for t in unique] or [0]),
          max_abs_camera_bias=max([abs(t[10]) for t in unique] or [0]),
          max_abs_residual=max([abs(t[11]) for t in unique] or [0]),
          same_direction=sum(t[10]*t[11]>0 for t in unique),
          ticks={str(t):record[t] for t in sorted(record)})
    return out


def main():
    if not __debug__:
        raise ValueError('Keep checks enabled')
    reply=read('results.json',SIGNATURE)
    lock=read('bound.json',reply['lock'])
    src=lock['sha256']
    d=read('design.npz',src['design.npz'])
    assert not reply['flags']['risk']
    notes=[]
    patterns={}
    for law in lock['laws'][:-1]:
        p=read(law+'_potential.npz',src[law+'_potential.npz'])
        y=read(law+'_labels.npz',reply['hashes'][law+'_labels.npz'])
        measured=wrap(p['axis']-y['theta'][:,None,None])
        clean=np.where(y['fault'][:,None,None],0.,measured)
        np.testing.assert_allclose(abs(clean).max(-1),y['max_angle_error'],rtol=0,atol=1.e-12)
        assert y['window_span'].max()<25
        outside=abs(clean)>.1200000001
        for a,optic in enumerate(lock['conditions']):
            for b,sensor in enumerate(lock['exposure']):
                for j,name in enumerate(lock['plans']):
                    summary=reply['arms']['_'.join((law,optic,sensor,name))]
                    fail=outside[:,a,b,j].any(-1)
                    assert int(fail.sum())==summary['all']['violated']
                    assert int(fail[d['keep']].sum())==summary['release']['violated']
                    assert not summary['all']['excluded']
        for i,a,b,j,k,u in zip(*np.nonzero(outside)):
            assert law=='E' and a==1
            path=f'bank/{law}_{i//40:02d}.npz'
            if path not in patterns:
                patterns[path]=read(path,src[path])['params']
            row=patterns[path][i%40]
            tick=int(d['grid'][d['ids'][j,u]])
            time=tick*.005
            # E has a known signed offset about the pivot. Recompute from its motion and the true arm.
            sign=row[2]*row[3]*(1-2*int(k))
            z=(y['theta'][i,j,k,u]-row[1])*sign
            mix=(z-.09)/(.5*np.pi-.18)
            assert -1.e-10<=mix<=1.+1.e-10
            rotation=sign*.09*(2*mix-1)
            error=clean[i,a,b,j,k,u]
            mask=int(p['feasible'][i,a,b,j,k])
            truth=int(y['truth'][i,a,b,j,k])
            assert mask&(1<<truth)
            notes.append([int(d['seed'][i]),int(d['keep'][i]),law,lock['conditions'][a],
                          lock['exposure'][b],list(lock['plans'])[j],int(k),tick,time,float(error),
                          float(rotation),float(wrap(error-rotation)),mask,truth])
    table=summarize(notes)
    assert table['released']['packets']==78
    assert table['released_spread6']['packets']==12
    buff=io.StringIO(newline='')
    output=csv.writer(buff,lineterminator='\n')
    output.writerow(['seed','release','law','optic','sensor','plan','world','tick','seconds',
                     'error_signed','camera_signed','residual_signed','feasible','truth'])
    output.writerows(notes)
    data=buff.getvalue().encode()
    record=dict(score=SIGNATURE,detail=sha256(data).hexdigest(),counts=table)
    write('breaches.csv',data)
    write('breaches.json',(json.dumps(record,indent=2)+'\n').encode())
    for name,x in table.items():
        print(name,{k:v for k,v in x.items() if k!='seeds'})


if __name__=='__main__':
    main()
