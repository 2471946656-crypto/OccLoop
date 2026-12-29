"""One local HTML file with paired full and partial contamination, first released case."""
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'duration'
DATA=ROOT/'trial'
SCORE='a300fcac503ec60754eb896fbc09e2bf740019072aeadc23cf8812a32a25f600'


def verify(name,hashes):
    raw=(DATA/name).read_bytes()
    assert sha256(raw).hexdigest()==hashes[name]
    if name.endswith('json'):
        return json.loads(raw)
    with np.load(DATA/name) as f:
        return dict(f)


def render():
    results=verify('results.json',{'results.json':SCORE})
    lock=verify('bound.json',{'bound.json':results['lock']})
    g=verify('design.npz',lock['sha256'])
    i=int(np.flatnonzero(g['keep'])[0])
    index=lock['policies'].index('clock_dp')
    plans=lock['plans']
    ids=g['ids']
    choices={}
    shots={}
    frames=[]
    lookup={}
    for k in 'JPYZ':
        ref=verify(k+'_labels.npz',results['hashes'])
        answer=verify(k+'_potential.npz',lock['sha256'])
        r=verify('bank/'+k+'_00.npz',lock['sha256'])
        assert i<40 and r['seed'][i]==g['seed'][i]
        images=r['values'][i].copy()
        images[:,:,1]+=images[:,:,0]
        for a,optic in enumerate(lock['conditions']):
            for b,sensor in enumerate(lock['exposure']):
                group='_'.join([k,optic,sensor])
                catalog=[]
                for j in range(len(g['grid'])):
                    row=[]
                    for v in (0,1):
                        for c in (0,1):
                            image=images[v,a,b,j,c]
                            y,x=np.nonzero(image)
                            code=np.column_stack([x,y,image[y,x]]).astype('u1').tobytes()
                            if code not in lookup:
                                lookup[code]=len(frames)
                                frames.append(b64encode(code).decode('ascii'))
                            row.append(lookup[code])
                    catalog.append(row)
                shots[group]=catalog
                for j,plan in enumerate(plans):
                    key=group+'_'+plan
                    idx=(i,a,b,j)
                    z=results['arms'][key]['release']
                    assert len(ids[j])==9
                    pairs=images[:,a,b][:,ids[j]]
                    diff=(pairs[0]!=pairs[1]).sum((1,2,3))
                    assert diff.sum()==ref['different_pixels'][idx]
                    m=z['coverage']['clock']
                    timeline=ref['actual'][i,j]
                    alt=answer['durations2'][idx]
                    flags=answer['masks'][idx]
                    valid=answer['valid'][idx]
                    align=np.array([562500,750000] if k in 'JP' else [550000,760000])
                    if r['params'][i,2]<0:
                        align=align[::-1]
                    start=align[:,None]-timeline-50000
                    stop=start+100000
                    lower=np.maximum(-11000,start).clip(-11000,11000)
                    upper=np.minimum(11000,stop).clip(-11000,11000)
                    dwell=upper-lower
                    np.testing.assert_array_equal(dwell,ref['dwell'][i,j])
                    tap=np.arange(-5,6)
                    a0=2000*tap-1000
                    length=(np.minimum(a0+2000,upper[...,None])-np.maximum(a0,lower[...,None])).clip(min=0)
                    np.testing.assert_array_equal(length.sum(-1),dwell)
                    base=length@(130+3*tap**2)
                    offset=(length@(33*tap))*r['polarity'][i,ids[j]]*b
                    dose=np.stack([base+offset,base-offset],axis=2)
                    assert dose.min()>=0 and dose.max()<=3520000
                    if k in 'JY':
                        dose=np.repeat(ref['fault'][i,j,:, :,None],2,axis=2)*3520000
                    choices[key]=dict(n=z['n'],good=m['correct'],bad=m['wrong_single'],empty=m['empty'],
                                      both=m['both'],lost=m['excluded'],invalid=z['invalid'],twins=z['twins'],
                                      angle=z['angle_bad'],timing=z['beyond'],
                                      forced={p:v['errors'] for p,v in z['rules'].items()},
                                      true=ref['truth'][idx].tolist(),valid=valid.astype(int).tolist(),
                                      required=alt.tolist(),sets=flags.tolist(),clock=timeline.tolist(),
                                      left=lower.tolist(),right=upper.tolist(),use=dose.tolist(),
                                      decide=answer['answer'][idx][:,index,0].tolist(),diff=diff.tolist(),
                                      fault=ref['fault'][i,j].astype(int).tolist())
    data=dict(plans=plans,tick=g['grid'].tolist(),seed=int(g['seed'][i]),shots=shots,
              choices=choices,frames=frames,origin=r['origin'][i].tolist())
    assert len(shots)==16 and len(choices)==48
    for name,d in choices.items():
        if name[0] in 'JY':
            p=choices[{'J':'P','Y':'Z'}[name[0]]+name[1:]]
            assert all(d[k]==p[k] for k in ('clock','left','right','true','fault'))
    template=(ROOT/'display.tmpl').read_text('utf-8')
    assert template.count('Q_DATA_ONCE')==1
    return template.replace('Q_DATA_ONCE',json.dumps(data,ensure_ascii=True,separators=(',',':'))).encode()


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise ValueError('Use --write only for first export')
    data=render()
    path=ROOT/'view.html'
    if sys.argv[1:] and not path.exists():
        path.write_bytes(data)
    assert path.read_bytes()==data
    print('Offline comparison verified',len(data),'bytes')
