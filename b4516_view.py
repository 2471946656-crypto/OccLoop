"""One local HTML file with all schedules, first group frames and empirical errors."""
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'bursts'
DATA=ROOT/'trial'
SCORE='f843b4bb28bf428ef12dba2ed1f90796b648fe4287e6fddeec3f1ad7a3d86a4a'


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
    index=lock['policies'].index('interval_dp')
    plans=lock['plans']
    ids=g['ids']
    choices={}
    shots={}
    frames=[]
    lookup={}
    for k in lock['laws']:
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
                    choices[key]=dict(n=z['packets'],good=z['correct'],bad=z['false_single'],empty=z['empty'],
                                      both=z['both'],lost=z['excluded'],violations=z['violated'],twins=z['twins'],
                                      forced={p:v['wrong'] for p,v in z['policies'].items()},
                                      true=ref['truth'][idx].tolist(),id=answer['feasible'][idx].tolist(),
                                      decide=answer['answer'][idx][:,index,0].tolist(),diff=diff.tolist(),
                                      fault=ref['fault'][i,j].astype(int).tolist())
    data=dict(plans=plans,tick=g['grid'].tolist(),seed=int(g['seed'][i]),shots=shots,
              choices=choices,frames=frames,origin=r['origin'][i].tolist())
    assert len(shots)==20 and len(choices)==100
    template=(ROOT/'display.tmpl').read_text('utf-8')
    assert template.count('N_DATA_ONCE')==1
    return template.replace('N_DATA_ONCE',json.dumps(data,ensure_ascii=True,separators=(',',':'))).encode()


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise ValueError('Use --write only for first export')
    data=render()
    path=ROOT/'view.html'
    if sys.argv[1:] and not path.exists():
        path.write_bytes(data)
    assert path.read_bytes()==data
    print('Verified offline comparison',len(data),'bytes')
